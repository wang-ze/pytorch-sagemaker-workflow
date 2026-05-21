"""SageMaker inference handlers for the CIFAR-10 CNN.

SageMaker calls four functions: model_fn, input_fn, predict_fn, output_fn.
"""
import io
import json
import logging
import sys
from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data_utils import CIFAR10_MEAN, CIFAR10_STD  # noqa: E402
from model import CIFAR10_CLASSES, SimpleCNN  # noqa: E402

logger = logging.getLogger(__name__)

JSON_CONTENT_TYPE = "application/json"
IMAGE_CONTENT_TYPE = "application/x-image"

_PREPROCESS = transforms.Compose([
    transforms.Resize((32, 32)),
    transforms.ToTensor(),
    transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
])


def model_fn(model_dir: str) -> SimpleCNN:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SimpleCNN()
    state = torch.load(Path(model_dir) / "model.pth", map_location=device)
    model.load_state_dict(state)
    model.to(device).eval()
    logger.info("Loaded model from %s onto %s", model_dir, device)
    return model


def input_fn(request_body, content_type: str = JSON_CONTENT_TYPE) -> torch.Tensor:
    if content_type == IMAGE_CONTENT_TYPE:
        image = Image.open(io.BytesIO(request_body)).convert("RGB")
        return _PREPROCESS(image).unsqueeze(0)
    if content_type == JSON_CONTENT_TYPE:
        payload = json.loads(request_body)
        # Expect either {"instances": [[...]]} or a raw nested list (already normalized 3x32x32)
        data = payload["instances"] if isinstance(payload, dict) else payload
        tensor = torch.tensor(data, dtype=torch.float32)
        if tensor.dim() == 3:
            tensor = tensor.unsqueeze(0)
        return tensor
    raise ValueError(f"Unsupported content type: {content_type}")


def predict_fn(input_tensor: torch.Tensor, model: SimpleCNN) -> dict:
    device = next(model.parameters()).device
    with torch.no_grad():
        logits = model(input_tensor.to(device))
        probs = torch.softmax(logits, dim=1).cpu().tolist()
    predictions = []
    for prob_row in probs:
        idx = int(max(range(len(prob_row)), key=lambda i: prob_row[i]))
        predictions.append({
            "label": CIFAR10_CLASSES[idx],
            "label_index": idx,
            "probabilities": prob_row,
        })
    return {"predictions": predictions}


def output_fn(prediction: dict, accept: str = JSON_CONTENT_TYPE) -> tuple[str, str]:
    if accept != JSON_CONTENT_TYPE:
        raise ValueError(f"Unsupported accept type: {accept}")
    return json.dumps(prediction), accept
