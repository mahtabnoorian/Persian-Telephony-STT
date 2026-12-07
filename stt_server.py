from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import uvicorn
import requests

app = FastAPI(title="STT Server")

LLM_URL = "http://127.0.0.1:8002/process_text"

class VoiceRequest(BaseModel):
    text: str
    session_id: str = "user1"

@app.post("/listen")
async def listen(payload: VoiceRequest):
    """متن (شبیه‌سازی STT) را می‌گیرد و به LLM می‌فرستد."""
    try:
        r = requests.post(
            LLM_URL,
            json={"text": payload.text, "session_id": payload.session_id},
            timeout=30,
        )
        r.raise_for_status()
        llm_response = r.json()
        
        return {
            "stt_text": payload.text,
            "llm_answer": llm_response.get("answer"),
            "session_id": payload.session_id
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/health")
def health():
    return {"status": "ok", "service": "STT"}

if __name__ == "__main__":
    print("✅ STT Server running on 0.0.0.0:8001")
    uvicorn.run(app, host="0.0.0.0", port=8001)