"""Download CIFAR-10 into ./data so notebooks can run offline."""
import argparse
from pathlib import Path

from torchvision import datasets


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="./data")
    args = parser.parse_args()

    data_dir = Path(args.data_dir).resolve()
    data_dir.mkdir(parents=True, exist_ok=True)
    print(f"Downloading CIFAR-10 to {data_dir}")
    datasets.CIFAR10(str(data_dir), train=True, download=True)
    datasets.CIFAR10(str(data_dir), train=False, download=True)
    print("Done.")


if __name__ == "__main__":
    main()
