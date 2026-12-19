from fastapi import FastAPI, UploadFile, File
from pydantic import BaseModel
import torch
from app.vision_model import predict_image
from app.llm_chat import ask_shuone

app = FastAPI(title="ShuOneAI API", version="1.0")

device = "cuda" if torch.cuda.is_available() else "cpu"

class ChatRequest(BaseModel):
    message: str

@app.get("/")
def health_check():
    return {
        "brand": "ShuOneAI",
        "status": "Online",
        "gpu": torch.cuda.get_device_name(0) if device == "cuda" else "CPU"
    }

@app.post("/chat")
def chat_endpoint(req: ChatRequest):
    reply = ask_shuone(req.message)
    return {"reply": reply}

@app.post("/vision")
async def vision_endpoint(file: UploadFile = File(...)):
    image_bytes = await file.read()
    result = predict_image(image_bytes)
    return {"filename": file.filename, **result}
