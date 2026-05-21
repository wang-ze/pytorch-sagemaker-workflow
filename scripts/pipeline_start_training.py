import argparse
import json
from pathlib import Path

import boto3
import sagemaker
from sagemaker.pytorch import PyTorch


def parse_args():
    parser = argparse.ArgumentParser(description="Start a SageMaker training job from CodeBuild or local shell.")
    parser.add_argument("--sagemaker-role-arn", required=True)
    parser.add_argument("--bucket", required=True)
    parser.add_argument("--data-s3-prefix", required=True)
    parser.add_argument("--output-s3-prefix", required=True)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--instance-type", default="ml.m5.large")
    parser.add_argument("--instance-count", type=int, default=1)
    parser.add_argument("--source-dir", default=".")
    return parser.parse_args()


def main():
    args = parse_args()
    session = sagemaker.Session()
    data_uri = f"s3://{args.bucket}/{args.data_s3_prefix.rstrip('/')}"
    output_uri = f"s3://{args.bucket}/{args.output_s3_prefix.rstrip('/')}/output"

    estimator = PyTorch(
        entry_point="train.py",
        source_dir=args.source_dir,
        role=args.sagemaker_role_arn,
        framework_version="2.1",
        py_version="py310",
        instance_count=args.instance_count,
        instance_type=args.instance_type,
        hyperparameters={
            "epochs": args.epochs,
            "batch-size": args.batch_size,
            "lr": args.lr,
        },
        output_path=output_uri,
        base_job_name="pytorch-cifar10-pipeline",
        sagemaker_session=session,
    )

    print("Starting SageMaker training job")
    estimator.fit({"train": data_uri}, wait=True, logs=True)

    metadata = {
        "training_job_name": estimator.latest_training_job.name,
        "model_data": estimator.model_data,
        "s3_output": output_uri,
    }
    Path("training_metadata.json").write_text(json.dumps(metadata, indent=2))
    print("Wrote training_metadata.json")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
