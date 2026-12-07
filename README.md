# Speech-to-Text (STT) for Call Center

A Persian speech-to-text system designed for intelligent call center applications. It converts user voice recordings into text using OpenAI Whisper and sends the results to an LLM server.

## Features

- Browser-based audio recording
- Voice Activity Detection (VAD) using Silero
- Persian speech recognition with Whisper
- Text normalization (ITN), including number conversion
- Audio preprocessing and silence removal
- Speech recognition evaluation using WER and CER
- HTML and JSON evaluation reports

## Requirements

- Python 3.9+
- FFmpeg

## Installation

Install the required packages:

```bash
pip install -r requirements.txt
```

## Usage

**1. Start the STT server:**

```bash
python stt_server.py
```

**2. Start the web interface:**

```bash
python web_ui.py
```

**3. Open your browser:**

```text
http://127.0.0.1:5000
```

Record your voice and the system will convert it into Persian text and send it to the LLM server.

## Evaluation

Run the evaluation pipeline:

```bash
python run_pipeline.py
```

The system generates:

- `evaluation_report.html`
- `evaluation_results.json`

## Technologies

Python · Flask · FastAPI · OpenAI Whisper · Silero VAD · PyTorch · Librosa
