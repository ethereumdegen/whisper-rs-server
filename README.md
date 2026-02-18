# whisper-rs-server

A lightweight voice-to-text server powered by [whisper-rs](https://github.com/tazz4843/whisper-rs) (whisper.cpp bindings). Built with actix-web and rate-limited via actix-governor.

## API

### `POST /transcribe`

Accepts multipart form data with an audio file, returns transcribed text.

**Request:**
```
Content-Type: multipart/form-data

Fields:
  audio: <binary audio file> (WebM/Opus, WAV, MP3, or any format ffmpeg supports)
  language: "en" (optional, defaults to "en")
```

**Response:**
```json
{ "text": "the transcribed text" }
```

**Limits:**
- Max file size: 25MB
- Rate limit: 10 requests/minute per IP

### `GET /health`

Returns server status.

```json
{ "status": "ok", "service": "whisper-server", "version": "0.1.0" }
```

## Running Locally

Requires `ffmpeg` on PATH and a whisper GGML model file.

```bash
# Download model (~148MB)
mkdir -p models
curl -L -o models/ggml-base.en.bin \
  https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-base.en.bin

# Run
WHISPER_MODEL_PATH=./models/ggml-base.en.bin cargo run
```

Server starts on port 9000 by default.

## Docker

```bash
docker build -t whisper-server .
docker run -p 9000:9000 whisper-server
```

The Dockerfile downloads the model at build time — no extra setup needed.

## Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `PORT` | `9000` | Server port |
| `WHISPER_MODEL_PATH` | `/app/models/ggml-base.en.bin` | Path to GGML model |
| `RUST_LOG` | `info` | Log level |

## Deploy to Railway

```bash
railway up
```

The included `railway.toml` configures health checks and restart policy.
