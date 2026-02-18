use actix_cors::Cors;
use actix_governor::{Governor, GovernorConfigBuilder};
use actix_multipart::Multipart;
use actix_web::{middleware::Logger, web, App, HttpResponse, HttpServer};
use futures_util::StreamExt;
use serde::Serialize;
use std::sync::Arc;
use tempfile::NamedTempFile;
use whisper_rs::{FullParams, SamplingStrategy, WhisperContext, WhisperContextParameters};

struct AppState {
    ctx: Arc<WhisperContext>,
}

#[derive(Serialize)]
struct TranscribeResponse {
    text: String,
}

#[derive(Serialize)]
struct ErrorResponse {
    error: String,
}

#[derive(Serialize)]
struct HealthResponse {
    status: &'static str,
    service: &'static str,
    version: &'static str,
}

async fn health() -> HttpResponse {
    HttpResponse::Ok().json(HealthResponse {
        status: "ok",
        service: "whisper-server",
        version: env!("CARGO_PKG_VERSION"),
    })
}

/// Convert any audio format to 16kHz mono f32 PCM via ffmpeg
fn audio_to_pcm(input_bytes: &[u8]) -> Result<Vec<f32>, String> {
    use std::io::Write;
    use std::process::Command;

    let mut input_file =
        NamedTempFile::new().map_err(|e| format!("Failed to create temp file: {}", e))?;
    input_file
        .write_all(input_bytes)
        .map_err(|e| format!("Failed to write audio data: {}", e))?;

    let output_file =
        NamedTempFile::new().map_err(|e| format!("Failed to create output temp file: {}", e))?;
    let output_path = output_file.path().to_str().unwrap().to_string() + ".raw";

    let result = Command::new("ffmpeg")
        .args([
            "-y",
            "-i",
            input_file.path().to_str().unwrap(),
            "-ar",
            "16000",
            "-ac",
            "1",
            "-f",
            "f32le",
            &output_path,
        ])
        .output()
        .map_err(|e| format!("Failed to run ffmpeg: {}", e))?;

    if !result.status.success() {
        let stderr = String::from_utf8_lossy(&result.stderr);
        return Err(format!("ffmpeg conversion failed: {}", stderr));
    }

    let raw =
        std::fs::read(&output_path).map_err(|e| format!("Failed to read PCM output: {}", e))?;
    let _ = std::fs::remove_file(&output_path);

    if raw.len() % 4 != 0 {
        return Err("Invalid PCM data length".to_string());
    }

    let samples: Vec<f32> = raw
        .chunks_exact(4)
        .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
        .collect();

    Ok(samples)
}

const MAX_AUDIO_SIZE: usize = 25 * 1024 * 1024; // 25MB

async fn transcribe(
    state: web::Data<AppState>,
    mut payload: Multipart,
) -> HttpResponse {
    // Parse multipart fields
    let mut audio_data: Vec<u8> = Vec::new();
    let mut _language = "en".to_string();

    while let Some(item) = payload.next().await {
        match item {
            Ok(mut field) => {
                let name = field.name().to_string();
                match name.as_str() {
                    "audio" => {
                        while let Some(chunk) = field.next().await {
                            match chunk {
                                Ok(data) => {
                                    audio_data.extend_from_slice(&data);
                                    if audio_data.len() > MAX_AUDIO_SIZE {
                                        return HttpResponse::PayloadTooLarge().json(ErrorResponse {
                                            error: "Audio file exceeds 25MB limit".to_string(),
                                        });
                                    }
                                }
                                Err(e) => {
                                    return HttpResponse::BadRequest().json(ErrorResponse {
                                        error: format!("Failed to read audio data: {}", e),
                                    });
                                }
                            }
                        }
                    }
                    "language" => {
                        if let Some(Ok(chunk)) = field.next().await {
                            _language = String::from_utf8_lossy(&chunk).to_string();
                        }
                    }
                    _ => {}
                }
            }
            Err(e) => {
                return HttpResponse::BadRequest().json(ErrorResponse {
                    error: format!("Failed to process multipart: {}", e),
                });
            }
        }
    }

    if audio_data.is_empty() {
        return HttpResponse::BadRequest().json(ErrorResponse {
            error: "No 'audio' field in multipart form".to_string(),
        });
    }

    // Convert audio to PCM (blocking)
    let pcm_samples = match tokio::task::spawn_blocking(move || audio_to_pcm(&audio_data)).await {
        Ok(Ok(samples)) => samples,
        Ok(Err(e)) => {
            return HttpResponse::UnprocessableEntity().json(ErrorResponse {
                error: format!("Audio conversion failed: {}", e),
            });
        }
        Err(e) => {
            return HttpResponse::InternalServerError().json(ErrorResponse {
                error: format!("Audio conversion task failed: {}", e),
            });
        }
    };

    if pcm_samples.is_empty() {
        return HttpResponse::UnprocessableEntity().json(ErrorResponse {
            error: "No audio samples after conversion".to_string(),
        });
    }

    // Run whisper inference (CPU-bound)
    let ctx = state.ctx.clone();
    let result = tokio::task::spawn_blocking(move || -> Result<String, String> {
        let mut params = FullParams::new(SamplingStrategy::Greedy { best_of: 1 });
        params.set_language(Some("en"));
        params.set_print_special(false);
        params.set_print_progress(false);
        params.set_print_realtime(false);
        params.set_print_timestamps(false);
        params.set_suppress_blank(true);
        params.set_suppress_nst(true);

        let mut wstate = ctx
            .create_state()
            .map_err(|e| format!("Failed to create whisper state: {}", e))?;

        wstate
            .full(params, &pcm_samples)
            .map_err(|e| format!("Whisper inference failed: {}", e))?;

        let num_segments = wstate
            .full_n_segments()
            .map_err(|e| format!("Failed to get segments: {}", e))?;
        let mut text = String::new();
        for i in 0..num_segments {
            if let Ok(segment) = wstate.full_get_segment_text(i) {
                text.push_str(&segment);
            }
        }

        Ok(text.trim().to_string())
    })
    .await;

    match result {
        Ok(Ok(text)) => HttpResponse::Ok().json(TranscribeResponse { text }),
        Ok(Err(e)) => HttpResponse::InternalServerError().json(ErrorResponse { error: e }),
        Err(e) => HttpResponse::InternalServerError().json(ErrorResponse {
            error: format!("Whisper task failed: {}", e),
        }),
    }
}

#[actix_web::main]
async fn main() -> std::io::Result<()> {
    dotenvy::dotenv().ok();

    if std::env::var("RUST_LOG").is_err() {
        std::env::set_var("RUST_LOG", "info");
    }
    env_logger::init();

    // Load whisper model
    let model_path = std::env::var("WHISPER_MODEL_PATH")
        .unwrap_or_else(|_| "/app/models/ggml-base.en.bin".to_string());

    log::info!("Loading whisper model from: {}", model_path);

    let ctx = WhisperContext::new_with_params(&model_path, WhisperContextParameters::default())
        .expect("Failed to load whisper model");

    log::info!("Whisper model loaded successfully");

    let state = web::Data::new(AppState {
        ctx: Arc::new(ctx),
    });

    let port: u16 = std::env::var("PORT")
        .unwrap_or_else(|_| "9000".to_string())
        .parse()
        .expect("PORT must be a valid number");

    // Rate limit: 10 requests per minute per IP
    let governor_conf = GovernorConfigBuilder::default()
        .seconds_per_request(6)
        .burst_size(10)
        .finish()
        .expect("Failed to build governor config");

    log::info!("Whisper server listening on 0.0.0.0:{}", port);

    HttpServer::new(move || {
        let cors = Cors::permissive();

        App::new()
            .app_data(state.clone())
            .app_data(web::PayloadConfig::new(MAX_AUDIO_SIZE))
            .wrap(Logger::default())
            .wrap(cors)
            .route("/health", web::get().to(health))
            .service(
                web::resource("/transcribe")
                    .wrap(Governor::new(&governor_conf))
                    .route(web::post().to(transcribe)),
            )
    })
    .bind(("0.0.0.0", port))?
    .run()
    .await
}
