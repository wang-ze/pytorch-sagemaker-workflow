import argparse
import json
from datetime import datetime
from pathlib import Path

import sagemaker
from sagemaker.pytorch import PyTorchModel


def parse_args():
    parser = argparse.ArgumentParser(description="Deploy a SageMaker endpoint from training metadata.")
    parser.add_argument("--sagemaker-role-arn", required=True)
    parser.add_argument("--training-metadata", default="training_metadata.json")
    parser.add_argument("--endpoint-name", default=None)
    parser.add_argument("--instance-type", default="ml.m5.large")
    parser.add_argument("--instance-count", type=int, default=1)
    return parser.parse_args()


def main():
    args = parse_args()
    metadata = json.loads(Path(args.training_metadata).read_text())
    model_data = metadata["model_data"]

    endpoint_name = args.endpoint_name or f"pytorch-cifar10-endpoint-{datetime.utcnow().strftime('%Y%m%d%H%M%S')}"
    session = sagemaker.Session()

    pytorch_model = PyTorchModel(
        model_data=model_data,
        role=args.sagemaker_role_arn,
        entry_point="inference.py",
        source_dir="src",
        framework_version="2.1",
        py_version="py310",
        sagemaker_session=session,
    )

    print(f"Deploying endpoint {endpoint_name} with model_data={model_data}")
    predictor = pytorch_model.deploy(
        initial_instance_count=args.instance_count,
        instance_type=args.instance_type,
        endpoint_name=endpoint_name,
    )

    deployment_metadata = {
        "endpoint_name": endpoint_name,
        "model_data": model_data,
        "endpoint_url": predictor.endpoint_name,
    }
    Path("deployment_metadata.json").write_text(json.dumps(deployment_metadata, indent=2))
    print("Wrote deployment_metadata.json")
    print(json.dumps(deployment_metadata, indent=2))


if __name__ == "__main__":
    main()
