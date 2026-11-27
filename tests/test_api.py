import io
import asyncio
from pathlib import Path

import pytest
import numpy as np
from fastapi import HTTPException
from PIL import Image, ImageDraw

from backend.app import inference
from backend.app.main import analyze, health


def jpeg_bytes(color=(30, 80, 120)):
    image = Image.new("RGB", (128, 128), (0, 0, 0))
    draw = ImageDraw.Draw(image)
    draw.ellipse((25, 18, 103, 110), fill=(135, 135, 135))
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG")
    return buffer.getvalue()


class MemoryUpload:
    def __init__(self, content, content_type):
        self.content_type = content_type
        self.content = content

    async def read(self, limit):
        return self.content[:limit]


def test_health_reports_missing_model(monkeypatch):
    monkeypatch.setattr(inference, "MODEL_PATH", Path("models/_missing_test_model.keras"))
    assert health() == {"status": "ok", "model_loaded": False}


def test_analyze_rejects_unsupported_media_type():
    with pytest.raises(HTTPException) as error:
        asyncio.run(analyze(MemoryUpload(b"not-an-image", "image/gif")))
    assert error.value.status_code == 400


def test_analyze_rejects_corrupt_image():
    with pytest.raises(HTTPException) as error:
        asyncio.run(analyze(MemoryUpload(b"not-an-image", "image/jpeg")))
    assert error.value.status_code == 400


def test_appearance_gate_rejects_document_like_image():
    document = Image.new("RGB", (500, 220), "white")
    draw = ImageDraw.Draw(document)
    for y in (35, 70, 105, 140, 175):
        draw.line((25, y, 475, y), fill=(70, 70, 70), width=3)
    accepted, reason = inference.validate_brain_mri_appearance(document)
    assert not accepted
    assert "does not look like a brain MRI" in reason


def test_appearance_gate_accepts_mri_like_scan():
    accepted, reason = inference.validate_brain_mri_appearance(Image.open(io.BytesIO(jpeg_bytes())))
    assert accepted, reason


def test_analyze_reports_missing_model(monkeypatch):
    monkeypatch.setattr(inference, "MODEL_PATH", Path("models/_missing_test_model.keras"))
    with pytest.raises(HTTPException) as error:
        asyncio.run(analyze(MemoryUpload(jpeg_bytes(), "image/jpeg")))
    assert error.value.status_code == 503
    assert "Model weights are not configured" in error.value.detail


def test_preprocess_resizes_and_converts_to_rgb():
    grayscale = Image.new("L", (40, 20), 128)
    original, batch = inference.preprocess(grayscale)
    assert original.mode == "RGB"
    assert batch.shape == (1, 224, 224, 3)
    assert batch.dtype.name == "float32"
    assert 126 <= batch[0, 0, 0, 0] <= 130


def test_no_tumor_labels_are_treated_as_negative_classes():
    assert inference._is_negative_class("notumor")
    assert inference._is_negative_class("no_tumor")
    assert not inference._is_negative_class("glioma")
