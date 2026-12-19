import requests

OLLAMA_URL = "http://localhost:11434/api/chat"
MODEL_NAME = "qwen2.5:3b"

chat_history = [
    {
        "role": "system",
        "content": (
            "You are ShuOneAI, a smart, concise, and helpful AI assistant created by Shubham. "
            "Keep your answers clear, direct, and easy to understand."
        )
    }
]

def ask_shuone(user_message: str) -> str:
    chat_history.append({"role": "user", "content": user_message})
    recent_messages = [chat_history[0]] + chat_history[-10:]

    payload = {
        "model": MODEL_NAME,
        "messages": recent_messages,
        "stream": False
    }

    try:
        response = requests.post(OLLAMA_URL, json=payload, timeout=60)
        response.raise_for_status()
        ai_reply = response.json()["message"]["content"]
        chat_history.append({"role": "assistant", "content": ai_reply})
        return ai_reply
    except requests.exceptions.ConnectionError:
        return "Error: Ollama is not running. Please open the Ollama app on Windows first."
    except Exception as e:
        return f"ShuOneAI Error: {str(e)}"
