"""Smoke tests for the model and inference handlers (no SageMaker dependency)."""
import io
import json
import sys
from pathlib import Path

import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from inference import IMAGE_CONTENT_TYPE, JSON_CONTENT_TYPE, input_fn, output_fn, predict_fn  # noqa: E402
from model import CIFAR10_CLASSES, SimpleCNN  # noqa: E402


def test_forward_pass_shape():
    model = SimpleCNN()
    x = torch.randn(2, 3, 32, 32)
    out = model(x)
    assert out.shape == (2, 10)


def test_classes_length():
    assert len(CIFAR10_CLASSES) == 10


def test_input_fn_image():
    img = Image.new("RGB", (32, 32), color=(128, 64, 32))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    tensor = input_fn(buf.getvalue(), IMAGE_CONTENT_TYPE)
    assert tensor.shape == (1, 3, 32, 32)


def test_input_fn_json():
    payload = json.dumps({"instances": [[[[0.0] * 32] * 32] * 3]})
    tensor = input_fn(payload, JSON_CONTENT_TYPE)
    assert tensor.shape == (1, 3, 32, 32)


def test_predict_and_output_roundtrip():
    model = SimpleCNN().eval()
    x = torch.randn(1, 3, 32, 32)
    result = predict_fn(x, model)
    body, content_type = output_fn(result, JSON_CONTENT_TYPE)
    parsed = json.loads(body)
    assert content_type == JSON_CONTENT_TYPE
    assert "predictions" in parsed
    pred = parsed["predictions"][0]
    assert pred["label"] in CIFAR10_CLASSES
    assert len(pred["probabilities"]) == 10
