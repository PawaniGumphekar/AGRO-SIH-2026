from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image


# Project root / models / ai / model.onnx
MODEL_PATH = Path(__file__).resolve().parents[2] / "models" / "ai" / "model.onnx"

CLASSES = [
    "bean_spot",
    "cassava_mosaic",
    "healthy",
    "maize_blight",
    "maize_rust",
]

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


# Load model once when the API starts
SESSION = ort.InferenceSession(
    str(MODEL_PATH),
    providers=["CPUExecutionProvider"],
)

INPUT_NAME = SESSION.get_inputs()[0].name
OUTPUT_NAME = SESSION.get_outputs()[0].name


def analyze_leaf(image: Image.Image):
    """
    Run crop-disease classification using the ONNX model.
    """

    # Convert image to RGB and resize to model input size
    img = image.convert("RGB").resize((224, 224))

    # Convert image to numpy
    arr = np.asarray(img, dtype=np.float32) / 255.0

    # ImageNet normalization
    arr = (arr - MEAN) / STD

    # HWC -> CHW and add batch dimension
    arr = arr.transpose(2, 0, 1)[None, ...].astype(np.float32)

    # Run ONNX inference
    logits = SESSION.run(
        [OUTPUT_NAME],
        {INPUT_NAME: arr},
    )[0][0]

    # Convert logits to probabilities
    exp_logits = np.exp(logits - np.max(logits))
    probabilities = exp_logits / np.sum(exp_logits)

    # Best class
    class_index = int(np.argmax(probabilities))
    confidence = float(probabilities[class_index])

    label = CLASSES[class_index]

    explanations = {
        "bean_spot": "Possible bean angular leaf spot detected.",
        "cassava_mosaic": "Possible cassava mosaic disease detected.",
        "healthy": "The model classified the leaf as healthy.",
        "maize_blight": "Possible maize Northern Leaf Blight detected.",
        "maize_rust": "Possible maize common rust detected.",
    }

    if confidence < 0.60:
        action = (
            "Take another clear photo from a different angle "
            "and validate the result with local agricultural advice."
        )
    elif label == "healthy":
        action = (
            "No disease class was predicted strongly. "
            "Continue normal crop monitoring."
        )
    else:
        action = (
            "Re-scan with a clear leaf image and validate the result "
            "with local agricultural advice before treatment."
        )

    return {
        "diagnosis": label,
        "confidence": round(confidence * 100, 1),
        "model": "ktt-crop-disease-classifier-onnx",
        "explanation": explanations[label],
        "recommended_action": action,
    }