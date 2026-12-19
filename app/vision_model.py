import io
import torch
from PIL import Image
from torchvision.models import mobilenet_v3_large, MobileNet_V3_Large_Weights

device = "cuda" if torch.cuda.is_available() else "cpu"

# Load pre-trained weights and image preprocessing transforms
weights = MobileNet_V3_Large_Weights.DEFAULT
model = mobilenet_v3_large(weights=weights).to(device)
model.eval()

preprocess = weights.transforms()
categories = weights.meta["categories"]

def predict_image(image_bytes: bytes) -> dict:
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    input_tensor = preprocess(image).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(input_tensor)
        probabilities = torch.nn.functional.softmax(outputs[0], dim=0)

    # Get top 3 predictions
    top3_prob, top3_catid = torch.topk(probabilities, 3)
    predictions = []
    for i in range(3):
        predictions.append({
            "label": categories[top3_catid[i]],
            "confidence": f"{round(top3_prob[i].item() * 100, 2)}%"
        })

    return {
        "device_used": torch.cuda.get_device_name(0) if device == "cuda" else "CPU",
        "top_predictions": predictions
    }
