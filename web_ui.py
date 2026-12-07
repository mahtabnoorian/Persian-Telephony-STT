from flask import Flask, request, jsonify, render_template_string
import requests
import os
import tempfile
import numpy as np
import soundfile as sf
import torch
import whisper
import librosa
from scipy.signal import resample_poly


try:
    from silero_vad import load_silero_vad, read_audio, get_speech_timestamps
except ImportError:
    print("لطفاً کتابخانه silero-vad را نصب کنید: pip install silero-vad")

app = Flask(__name__)

STT_SERVER_URL = "http://127.0.0.1:8001/listen"

print("در حال لود کردن مدل Whisper... (لطفا صبر کنید)")
device = "cuda" if torch.cuda.is_available() else "cpu"

model = whisper.load_model("small", device=device, download_root="./models")

print("در حال لود کردن مدل VAD...")
vad_model = load_silero_vad()
print("مدل‌ها با موفقیت لود شدند!")

HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="fa" dir="rtl">
<head>
    <meta charset="UTF-8">
    <title>دستیار هوشمند کارمندان</title>
    <link href="https://cdn.fontcdn.ir/Font/Persian/Vazir/Vazir.css" rel="stylesheet" type="text/css">
    <style>
        :root { --primary: #007BFF; --primary-hover: #0056b3; --danger: #DC3545; --bg: #F4F7F6; --card: #FFFFFF; --text: #202124; --muted: #5F6368; --border: #E0E0E0; }
        body { font-family: 'Vazir', sans-serif; background-color: var(--bg); color: var(--text); margin: 0; padding: 40px 20px; display: flex; flex-direction: column; align-items: center; }
        .header { font-size: 24px; font-weight: bold; margin-bottom: 30px; color: var(--text); }
        .controls { display: flex; gap: 15px; margin-bottom: 30px; align-items: center; }
        button { font-family: 'Vazir', sans-serif; font-size: 16px; font-weight: bold; padding: 12px 30px; border: none; border-radius: 8px; cursor: pointer; transition: all 0.3s; display: flex; align-items: center; gap: 8px; }
        #recordBtn { background-color: var(--primary); color: white; }
        #recordBtn:hover { background-color: var(--primary-hover); }
        #recordBtn.recording { background-color: var(--danger); animation: pulse 1.5s infinite; }
        @keyframes pulse { 0% { box-shadow: 0 0 0 0 rgba(220, 53, 69, 0.7); } 70% { box-shadow: 0 0 0 10px rgba(220, 53, 69, 0); } 100% { box-shadow: 0 0 0 0 rgba(220, 53, 69, 0); } }
        .results-container { display: flex; gap: 20px; width: 100%; max-width: 1000px; }
        .card { background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 20px; flex: 1; min-height: 200px; box-shadow: 0 4px 6px rgba(0,0,0,0.05); }
        .card h3 { margin-top: 0; color: var(--text); border-bottom: 2px solid var(--bg); padding-bottom: 10px; font-size: 18px; }
        .card-content { font-size: 15px; line-height: 1.6; color: var(--muted); white-space: pre-wrap; }
        #status { color: var(--primary); font-weight: bold; }
    </style>
</head>
<body>
    <div class="header">🤖 دستیار هوشمند کارمندان</div>
    
    <div class="controls">
        <button id="recordBtn" onclick="toggleRecord()">🎙️ شروع ضبط</button>
        <div id="status">آماده به کار</div>
    </div>

    <div class="results-container">
        <div class="card">
            <h3>📝 متن استخراج‌شده (STT)</h3>
            <div id="sttText" class="card-content">در انتظار ضبط صدا...</div>
        </div>
        <div class="card">
            <h3>🤖 پاسخ هوش مصنوعی (LLM)</h3>
            <div id="llmText" class="card-content">در انتظار پاسخ...</div>
        </div>
    </div>

    <script>
        let mediaRecorder;
        let audioChunks = [];
        let isRecording = false;
        const recordBtn = document.getElementById('recordBtn');
        const statusDiv = document.getElementById('status');
        const sttTextDiv = document.getElementById('sttText');
        const llmTextDiv = document.getElementById('llmText');

        async function toggleRecord() {
            if (!isRecording) {
                try {
                    const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
                    mediaRecorder = new MediaRecorder(stream);
                    audioChunks = [];
                    mediaRecorder.ondataavailable = event => { audioChunks.push(event.data); };
                    mediaRecorder.onstop = async () => {
                        const audioBlob = new Blob(audioChunks, { type: 'audio/webm' });
                        statusDiv.textContent = "در حال تبدیل فرمت صدا...";
                        const wavBlob = await convertToWav(audioBlob);
                        statusDiv.textContent = "در حال حذف سکوت و پردازش...";
                        await sendAudioToServer(wavBlob);
                        stream.getTracks().forEach(track => track.stop());
                    };
                    mediaRecorder.start();
                    isRecording = true;
                    recordBtn.textContent = "⏹️ توقف و ارسال";
                    recordBtn.classList.add('recording');
                    statusDiv.textContent = "در حال ضبط صدا...";
                    sttTextDiv.textContent = "...";
                    llmTextDiv.textContent = "...";
                } catch (err) { alert("خطا در دسترسی به میکروفون: " + err.message); }
            } else {
                mediaRecorder.stop();
                isRecording = false;
                recordBtn.textContent = "🎙️ شروع ضبط";
                recordBtn.classList.remove('recording');
            }
        }

        async function convertToWav(audioBlob) {
            const audioCtx = new (window.AudioContext || window.webkitAudioContext)();
            const arrayBuffer = await audioBlob.arrayBuffer();
            const audioBuffer = await audioCtx.decodeAudioData(arrayBuffer);
            const numOfChan = audioBuffer.numberOfChannels;
            const length = audioBuffer.length * numOfChan * 2 + 44;
            const buffer = new ArrayBuffer(length);
            const view = new DataView(buffer);
            const channels = [];
            let i, sample, offset = 0, pos = 0;
            function setUint16(data) { view.setUint16(pos, data, true); pos += 2; }
            function setUint32(data) { view.setUint32(pos, data, true); pos += 4; }
            setUint32(0x46464952); setUint32(length - 8); setUint32(0x45564157);
            setUint32(0x20746d66); setUint32(16); setUint16(1); setUint16(numOfChan);
            setUint32(audioBuffer.sampleRate); setUint32(audioBuffer.sampleRate * 2 * numOfChan);
            setUint16(numOfChan * 2); setUint16(16); setUint32(0x61746164);
            setUint32(length - pos - 4);
            for (i = 0; i < audioBuffer.numberOfChannels; i++) channels.push(audioBuffer.getChannelData(i));
            while (pos < length) {
                for (i = 0; i < numOfChan; i++) {
                    sample = Math.max(-1, Math.min(1, channels[i][offset]));
                    sample = (sample < 0 ? sample * 0x8000 : sample * 0x7FFF) | 0;
                    view.setInt16(pos, sample, true);
                    pos += 2;
                }
                offset++;
            }
            return new Blob([buffer], { type: "audio/wav" });
        }

        async function sendAudioToServer(blob) {
            const formData = new FormData();
            formData.append('audio', blob, 'recording.wav');
            try {
                const response = await fetch('/process', { method: 'POST', body: formData });
                const data = await response.json();
                if (response.ok) {
                    sttTextDiv.textContent = data.stt_text || "(متنی تشخیص داده نشد)";
                    llmTextDiv.textContent = data.llm_answer || "(پاسخی دریافت نشد)";
                    statusDiv.textContent = "✅ پردازش با موفقیت انجام شد.";
                    statusDiv.style.color = "#28a745";
                } else {
                    sttTextDiv.textContent = "خطا: " + (data.error || "خطای ناشناخته");
                    statusDiv.textContent = "❌ خطا در پردازش";
                    statusDiv.style.color = "#DC3545";
                }
            } catch (err) {
                sttTextDiv.textContent = "خطای شبکه: " + err.message;
                statusDiv.textContent = "❌ خطای ارتباط با سرور";
                statusDiv.style.color = "#DC3545";
            }
        }
    </script>
</body>
</html>
"""

@app.route('/')
def index():
    return render_template_string(HTML_TEMPLATE)

@app.route('/process', methods=['POST'])
def process():
    if 'audio' not in request.files:
        return jsonify({"error": "فایل صوتی یافت نشد"}), 400
    
    audio_file = request.files['audio']
    tmp_path = os.path.join(tempfile.gettempdir(), "web_record_temp.wav")
    audio_file.save(tmp_path)

    try:
       
        audio_data, sr = sf.read(tmp_path)
        if audio_data.ndim > 1:
            audio_data = audio_data[:, 0]
            
        if sr != 16000:
            audio_data = resample_poly(audio_data, 16000, sr).astype(np.float32)

       
        try:
          
            audio_tensor = torch.from_numpy(audio_data)
            speech_timestamps = get_speech_timestamps(
                audio_tensor,
                vad_model,
                sampling_rate=16000,
                threshold=0.5,                 
                min_silence_duration_ms=500,   
                min_speech_duration_ms=250     
            )
            
            if len(speech_timestamps) > 0:
                clean_audio_chunks = []
                for ts in speech_timestamps:
                    clean_audio_chunks.append(audio_data[ts['start']:ts['end']])
                audio_data = np.concatenate(clean_audio_chunks)
            else:
                pass
        except Exception as e:
            print(f"⚠️ خطا در VAD: {e}")
            pass

        result = model.transcribe(audio_data, language="fa")
        stt_text = result["text"].strip()

        if not stt_text:
            return jsonify({"stt_text": "(صحبتی تشخیص داده نشد)", "llm_answer": "-"})

        payload = {"text": stt_text, "session_id": "web_ui"}
        response = requests.post(STT_SERVER_URL, json=payload, timeout=60)
        response.raise_for_status()
        
        llm_data = response.json()
        
        return jsonify({
            "stt_text": stt_text,
            "llm_answer": llm_data.get("llm_answer", "پاسخی دریافت نشد")
        })

    except requests.exceptions.ConnectionError:
        return jsonify({"error": "سرور LLM (هم‌تیمی) خاموش است یا آی‌پی اشتباه است."}), 500
    except Exception as e:
        return jsonify({"error": f"خطا در پردازش: {str(e)}"}), 500
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

if __name__ == "__main__":
    print("✅ Web UI running on http://127.0.0.1:5000")
    app.run(host="127.0.0.1", port=5000, debug=True)