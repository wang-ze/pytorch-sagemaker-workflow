"""SageMaker PyTorch training entry point.

Reads SageMaker environment variables, trains a SimpleCNN on CIFAR-10,
and writes the trained weights to SM_MODEL_DIR/model.pth.

Run inside the SageMaker PyTorch DLC; can also be invoked locally:
    python src/train.py --data-dir ./data --model-dir ./model --epochs 1
"""
import argparse
import json
import logging
import os
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim

# Allow imports whether invoked as a script or as a module
sys.path.insert(0, str(Path(__file__).resolve().parent))
from data_utils import get_dataloaders  # noqa: E402
from model import SimpleCNN  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=int(os.environ.get("SM_HP_EPOCHS", 5)))
    parser.add_argument("--batch-size", type=int, default=int(os.environ.get("SM_HP_BATCH_SIZE", 128)))
    parser.add_argument("--lr", type=float, default=float(os.environ.get("SM_HP_LR", 1e-3)))
    parser.add_argument("--num-workers", type=int, default=2)

    # SageMaker channels / dirs (fall back to local dirs for offline runs)
    parser.add_argument("--data-dir", type=str, default=os.environ.get("SM_CHANNEL_TRAIN", "./data"))
    parser.add_argument("--model-dir", type=str, default=os.environ.get("SM_MODEL_DIR", "./model"))
    parser.add_argument("--output-data-dir", type=str, default=os.environ.get("SM_OUTPUT_DATA_DIR", "./output"))
    parser.add_argument("--num-gpus", type=int, default=int(os.environ.get("SM_NUM_GPUS", 0)))
    return parser.parse_args()


def train_one_epoch(model, loader, criterion, optimizer, device) -> float:
    model.train()
    running_loss = 0.0
    seen = 0
    for inputs, targets in loader:
        inputs, targets = inputs.to(device, non_blocking=True), targets.to(device, non_blocking=True)
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()
        running_loss += loss.item() * inputs.size(0)
        seen += inputs.size(0)
    return running_loss / seen


@torch.no_grad()
def evaluate(model, loader, criterion, device) -> tuple[float, float]:
    model.eval()
    total_loss = 0.0
    correct = 0
    seen = 0
    for inputs, targets in loader:
        inputs, targets = inputs.to(device, non_blocking=True), targets.to(device, non_blocking=True)
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        total_loss += loss.item() * inputs.size(0)
        correct += (outputs.argmax(1) == targets).sum().item()
        seen += inputs.size(0)
    return total_loss / seen, correct / seen


def main() -> None:
    args = parse_args()
    Path(args.model_dir).mkdir(parents=True, exist_ok=True)
    Path(args.output_data_dir).mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if args.num_gpus > 0 and torch.cuda.is_available() else "cpu")
    logger.info("Using device %s", device)

    train_loader, test_loader = get_dataloaders(
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        # Inside SageMaker, the data is staged into the channel dir already.
        download=os.environ.get("SM_CHANNEL_TRAIN") is None,
    )

    model = SimpleCNN().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr)

    metrics = []
    for epoch in range(1, args.epochs + 1):
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc = evaluate(model, test_loader, criterion, device)
        logger.info(
            "epoch=%d train_loss=%.4f val_loss=%.4f val_acc=%.4f",
            epoch, train_loss, val_loss, val_acc,
        )
        metrics.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss, "val_acc": val_acc})

    model_path = Path(args.model_dir) / "model.pth"
    torch.save(model.state_dict(), model_path)
    logger.info("Saved model to %s", model_path)

    with open(Path(args.output_data_dir) / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)


if __name__ == "__main__":
    main()
