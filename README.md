# Persian Telephony STT (Speech-to-Text)

A web-based STT module for a call center assistant. It records audio from the browser, removes silence/noise, transcribes Persian speech using OpenAI Whisper, normalizes numbers (ITN), and sends the text to the LLM server.

## ✨ Features
- **Web UI:** Record audio directly from the browser.
- **Audio Preprocessing:** Uses **Silero VAD** to remove silence and background noise.
- **STT Engine:** Optimized **OpenAI Whisper** for Persian language.
- **Text Normalization (ITN):** Converts spoken numbers (e.g., "صفر نهصد") to digits (e.g., "0912").
- **Evaluation:** Calculates WER and CER metrics, generating HTML/JSON reports.

## 🛠️ Prerequisites
- Python 3.9+
- **FFmpeg** installed and added to system PATH.

## ⚙️ Setup & Run

**1. Install dependencies:**
```bash
pip install -r requirements.txt
2. Start the bridge server (connects STT to LLM):

bash
python stt_server.py
3. Start the Web UI:

bash
python web_ui.py
4. Usage:
Open http://127.0.0.1:5000 in your browser, click "Start Recording", speak, and stop. The transcribed text and LLM response will appear on the screen.

📂 Project Structure
web_ui.py: Flask web interface, audio recording, and Whisper processing.

stt_server.py: FastAPI server bridging the STT text to the LLM.

run_pipeline.py: Evaluation script (calculates WER/CER, generates reports).

record_calls.py: Tkinter GUI for recording 8kHz stereo datasets.

📊 Evaluation
To test model accuracy on your dataset (dataset_calls/):

bash
python run_pipeline.py
This generates evaluation_report.html and evaluation_results.json.

🔗 Network Configuration
Before running, update the IP addresses in these files:

In web_ui.py: Set STT_SERVER_URL = "http://127.0.0.1:8001/listen"

In stt_server.py: Set LLM_URL = "http://<YOUR_TEAMMATE_IP>:8002/process_text"

text

---
