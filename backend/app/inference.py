"""Model loading, image preprocessing, prediction, and Grad-CAM helpers."""

from __future__ import annotations

import base64
import io
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image

IMAGE_SIZE = (224, 224)
MIN_CLASS_SCORE = 0.60
MODEL_PATH = Path(os.getenv("BRAIN_MODEL_PATH", "models/brain_mri.keras"))
LABELS_PATH = Path(os.getenv("BRAIN_LABELS_PATH", "models/labels.json"))

_model = None
_labels: list[str] | None = None


def load_model():
    global _model, _labels
    if _model is not None:
        return _model
    if not MODEL_PATH.is_file():
        return None
    import tensorflow as tf

    _model = tf.keras.models.load_model(MODEL_PATH)
    if not LABELS_PATH.is_file():
        _model = None
        raise RuntimeError(
            f"Class labels are missing at {LABELS_PATH}. Set BRAIN_LABELS_PATH to the labels.json saved during training."
        )
    _labels = json.loads(LABELS_PATH.read_text(encoding="utf-8"))
    if not isinstance(_labels, list) or not all(isinstance(label, str) for label in _labels):
        _model = None
        raise RuntimeError("The labels file must contain a JSON array of class names.")
    output_count = int(_model.output_shape[-1])
    expected_count = 2 if output_count == 1 else output_count
    if len(_labels) != expected_count:
        _model = None
        raise RuntimeError(
            f"Model output has {expected_count} classes but labels file has {len(_labels)} entries."
        )
    return _model


def preprocess(image: Image.Image) -> tuple[Image.Image, np.ndarray]:
    original = image.convert("RGB")
    resized = original.resize(IMAGE_SIZE, Image.Resampling.LANCZOS)
    # Keep the 0-255 range here; the trained model rescales values for MobileNetV2.
    batch = np.asarray(resized, dtype=np.float32)[None, ...]
    return original, batch


def validate_brain_mri_appearance(image: Image.Image) -> tuple[bool, str]:
    """Conservative appearance gate to reject obvious non-scan uploads before inference.

    This is a plausibility check, not a validated modality or anatomy classifier.
    """
    width, height = image.size
    aspect = width / max(height, 1)
    if not (0.55 <= aspect <= 1.8):
        return False, "This image does not look like a brain MRI scan. Upload a single brain MRI image, not a document or screenshot."
    preview = image.convert("RGB").resize((256, 256), Image.Resampling.BILINEAR)
    rgb = np.asarray(preview, dtype=np.float32)
    gray = rgb.mean(axis=2)
    border_width = 16
    border = np.concatenate((
        gray[:border_width, :].ravel(), gray[-border_width:, :].ravel(),
        gray[:, :border_width].ravel(), gray[:, -border_width:].ravel(),
    ))
    if float(np.mean(border < 50)) < 0.20 or float(np.mean(border)) > 120:
        return False, "This image does not look like a brain MRI scan. Upload a single brain MRI image with the scan visible against its dark background."
    if float(np.mean(gray > 235)) > 0.60 or float(np.std(gray)) < 12:
        return False, "This image does not contain enough MRI-like image detail to analyze. Choose a clear brain MRI scan."
    return True, ""


def _find_last_conv_layer(model) -> str | None:
    for layer in reversed(model.layers):
        if isinstance(layer, __import__("tensorflow").keras.layers.Conv2D):
            return layer.name
        if isinstance(layer, __import__("tensorflow").keras.Model):
            nested = _find_last_conv_layer(layer)
            if nested:
                return nested
    return None


def _gradcam_model(model, tf):
    """Build a Grad-CAM model for a flat CNN or a nested transfer-learning backbone."""
    for index, layer in enumerate(model.layers):
        if isinstance(layer, tf.keras.Model):
            conv_name = _find_last_conv_layer(layer)
            if not conv_name:
                continue
            conv_layer = layer.get_layer(conv_name)
            x = model.inputs[0]
            for preceding in model.layers[1:index]:
                x = preceding(x)
            feature_model = tf.keras.Model(layer.inputs, [conv_layer.output, layer.output])
            conv_outputs, backbone_output = feature_model(x, training=False)
            predictions = backbone_output
            for following in model.layers[index + 1:]:
                predictions = following(predictions)
            return tf.keras.Model(model.inputs, [conv_outputs, predictions])
    conv_name = _find_last_conv_layer(model)
    if not conv_name:
        return None
    conv_layer = model.get_layer(conv_name)
    return tf.keras.Model(model.inputs, [conv_layer.output, model.output])


def _gradcam_overlay(model, batch: np.ndarray, original: Image.Image) -> str | None:
    import tensorflow as tf

    try:
        grad_model = _gradcam_model(model, tf)
        if grad_model is None:
            return None
        with tf.GradientTape() as tape:
            conv_outputs, predictions = grad_model(batch, training=False)
            class_index = tf.argmax(predictions[0])
            score = predictions[:, class_index]
        grads = tape.gradient(score, conv_outputs)
        weights = tf.reduce_mean(grads, axis=(0, 1, 2))
        heatmap = tf.reduce_sum(conv_outputs[0] * weights, axis=-1)
        heatmap = tf.maximum(heatmap, 0)
        heatmap /= tf.maximum(tf.reduce_max(heatmap), tf.keras.backend.epsilon())
        heat = tf.image.resize(heatmap[..., None], (original.height, original.width)).numpy()[..., 0]
        # Simple red-yellow intensity map, blended at low opacity for context.
        color = np.stack((np.ones_like(heat), np.clip(heat * 1.4, 0, 1), np.zeros_like(heat)), axis=-1)
        base = np.asarray(original, dtype=np.float32) / 255.0
        overlay = np.clip(base * (1 - heat[..., None] * 0.38) + color * heat[..., None] * 0.38, 0, 1)
        buf = io.BytesIO()
        Image.fromarray((overlay * 255).astype(np.uint8)).save(buf, format="PNG")
        return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
    except (ValueError, TypeError, AttributeError):
        return None


def _is_negative_class(label: str) -> bool:
    normalized = label.casefold().replace(" ", "").replace("_", "").replace("-", "")
    return normalized in {"notumor", "normal", "healthy", "negative"}


def predict(image: Image.Image) -> dict:
    model = load_model()
    if model is None:
        raise RuntimeError("Model weights are not configured. Train a model and set BRAIN_MODEL_PATH.")
    original, batch = preprocess(image)
    raw = np.asarray(model.predict(batch, verbose=0))[0].astype(float)
    # Handle single sigmoid output as binary and multi-class softmax outputs.
    labels = _labels or [f"class_{i}" for i in range(len(raw))]
    if len(raw) == 1:
        positive = float(np.clip(raw[0], 0, 1))
        probabilities = [1.0 - positive, positive]
        if len(labels) != 2:
            labels = ["no_tumor", "tumor"]
    else:
        probabilities = raw.tolist()
        if len(labels) != len(probabilities):
            labels = [f"class_{i}" for i in range(len(probabilities))]
    index = int(np.argmax(probabilities))
    prediction = labels[index]
    confidence = float(probabilities[index])
    if confidence < MIN_CLASS_SCORE:
        return {
            "prediction": "uncertain",
            "confidence": confidence,
            "class_probabilities": {},
            "heatmap_data_url": None,
            "summary": "No class prediction was returned because the model score was too uncertain. Try a clear brain MRI image.",
            "disclaimer": "Research screening aid only; not a diagnosis. A qualified clinician must interpret imaging.",
        }
    flagged = not _is_negative_class(prediction)
    return {
        "prediction": prediction,
        "confidence": confidence,
        "class_probabilities": dict(zip(labels, map(float, probabilities))),
        "heatmap_data_url": _gradcam_overlay(model, batch, original),
        "summary": "The model flagged this image for professional review." if flagged else "The model did not flag this image; this does not rule out disease.",
        "disclaimer": "Research screening aid only; not a diagnosis. A qualified clinician must interpret imaging.",
    }
