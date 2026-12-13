
import json
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
from flask import Flask, request, jsonify

app = Flask(__name__)

# Load class names
with open("classes.json", "r") as f:
    classes = json.load(f)

# Load metrics
with open("metrics.json", "r") as f:
    metrics = json.load(f)

# Create ResNet50 model
model = models.resnet50(weights=None)
model.fc = nn.Linear(model.fc.in_features, 101)

# Load trained weights
state_dict = torch.load("model.pt", map_location="cpu", weights_only=True)
model.load_state_dict(state_dict)
model.eval()

# Image preprocessing
transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

@app.route("/accuracy", methods=["GET"])
def accuracy():
    return jsonify({
        "accuracy": metrics["accuracy"],
        "model_version": metrics["model_version"],
        "trained_on_batch": metrics["trained_on_batch"],
        "gpus": metrics["gpus"],
        "train_minutes": metrics["train_minutes"],
        "student_id": metrics["student_id"]
    })

@app.route("/predict", methods=["POST"])
def predict():
    if "image" not in request.files:
        return jsonify({"error": "Please upload an image"}), 400

    try:
        image = Image.open(request.files["image"]).convert("RGB")
        tensor = transform(image).unsqueeze(0)

        with torch.no_grad():
            output = model(tensor)
            probabilities = torch.softmax(output, dim=1)
            confidence, predicted = torch.max(probabilities, 1)

        return jsonify({
            "label": classes[predicted.item()],
            "confidence": round(confidence.item(), 4)
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 400

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8000)
