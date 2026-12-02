"""Inference utilities and HAM10000 class metadata for SkinScan AI."""

from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model" / "skinscan_mobilenetv2.keras"
IMG_SIZE = (224, 224)

# Fixed alphabetical order matching HAM10000 `dx` labels (uppercased).
CLASS_NAMES = ["AKIEC", "BCC", "BKL", "DF", "MEL", "NV", "VASC"]

CLASS_INFO: dict[str, dict[str, str]] = {
    "AKIEC": {
        "name": "Actinic Keratoses and Intraepithelial Carcinoma",
        "type": "Pre-malignant / Early non-invasive lesion",
        "description": (
            "Rough, scaly patches or plaques caused by cumulative sun (UV) exposure. "
            "Actinic keratoses can sometimes progress to squamous cell carcinoma if untreated."
        ),
        "common_features": "Dry, scaly or crusty texture; reddish or brownish macules on sun-exposed skin.",
    },
    "BCC": {
        "name": "Basal Cell Carcinoma",
        "type": "Malignant (slow-growing skin cancer)",
        "description": (
            "The most common form of skin cancer, arising from basal cells in the epidermis. "
            "It grows slowly and rarely spreads, but requires medical evaluation and removal."
        ),
        "common_features": "Pearly or translucent border, arborizing blood vessels, or central ulceration.",
    },
    "BKL": {
        "name": "Benign Keratosis-like Lesions",
        "type": "Benign",
        "description": (
            "Non-cancerous skin growths including seborrheic keratoses, solar lentigines, "
            "and lichen planus-like keratoses. Often appear with age or sun exposure."
        ),
        "common_features": "Stuck-on appearance, comedo-like openings, milia-like cysts, or well-defined borders.",
    },
    "DF": {
        "name": "Dermatofibroma",
        "type": "Benign",
        "description": (
            "A common, harmless fibrous skin nodule that often develops after minor skin injury "
            "such as an insect bite."
        ),
        "common_features": "Firm small bump with a central white scar-like patch and peripheral pigment network.",
    },
    "MEL": {
        "name": "Melanoma",
        "type": "Malignant (high-risk skin cancer)",
        "description": (
            "A serious form of skin cancer developing from pigment-producing melanocytes. "
            "Early detection and prompt clinical examination by a dermatologist are critical."
        ),
        "common_features": "Asymmetry, irregular borders, multiple colors, atypical pigment network, or rapid change.",
    },
    "NV": {
        "name": "Melanocytic Nevi",
        "type": "Benign",
        "description": (
            "Common benign moles formed by clusters of melanocytes. Most are harmless, "
            "though changing or atypical moles should be checked by a clinician."
        ),
        "common_features": "Symmetric shape, uniform color, regular pigment network, globules, or homogeneous pattern.",
    },
    "VASC": {
        "name": "Vascular Lesions",
        "type": "Benign",
        "description": (
            "Lesions formed by blood vessels in the skin, such as cherry angiomas, "
            "angiokeratomas, or pyogenic granulomas."
        ),
        "common_features": "Well-demarcated red, purple, or bluish vascular lacunae.",
    },
}


def model_exists(model_path: Path = MODEL_PATH) -> bool:
    """Return True if the trained MobileNetV2 model file is present."""
    return Path(model_path).is_file()


def load_trained_model(model_path: Path = MODEL_PATH) -> Any:
    """Load and return the trained Keras model from disk."""
    path = Path(model_path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Trained model not found at '{path}'. Run 'python train.py' first."
        )
    import tensorflow as tf

    return tf.keras.models.load_model(path)


def preprocess_image(image: Image.Image) -> np.ndarray:
    """Resize a PIL image to 224x224 RGB and apply MobileNetV2 preprocessing."""
    from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

    rgb_image = image.convert("RGB").resize(IMG_SIZE, Image.Resampling.BILINEAR)
    img_array = np.asarray(rgb_image, dtype=np.float32)
    batch = np.expand_dims(img_array, axis=0)
    return preprocess_input(batch)


def predict_image(image: Image.Image, model: Any = None) -> dict[str, Any]:
    """Classify a dermoscopic image into the 7 HAM10000 categories."""
    if model is None:
        model = load_trained_model()

    input_batch = preprocess_image(image)
    probs = model.predict(input_batch, verbose=0)[0]

    probabilities = {
        label: float(probs[idx]) for idx, label in enumerate(CLASS_NAMES)
    }
    predicted_class = max(probabilities, key=probabilities.get)

    return {
        "predicted_class": predicted_class,
        "confidence": probabilities[predicted_class],
        "probabilities": probabilities,
        "info": CLASS_INFO[predicted_class],
    }
