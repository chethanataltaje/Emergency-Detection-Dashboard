from transformers import DistilBertTokenizer, DistilBertForSequenceClassification
import torch

# Load trained model
tokenizer = DistilBertTokenizer.from_pretrained("saved_model")
model = DistilBertForSequenceClassification.from_pretrained("saved_model")

# Set device (use GPU if available)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)
model.eval()

# Labels (must match training)
labels = [
    "Fire Emergency",
    "Traffic Accident",
    "Medical Emergency",
    "Crime",
    "Non-Emergency"
]

def predict(text):
    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding=True
    )

    # Move to GPU if available
    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model(**inputs)

    probs = torch.nn.functional.softmax(outputs.logits, dim=1)
    confidence, predicted_class = torch.max(probs, dim=1)

    return {
        "label": labels[predicted_class.item()],
        "confidence": float(confidence.item())
    }