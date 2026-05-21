# PyTorch + SageMaker End-to-End Workflow

End-to-end image classification on CIFAR-10 using PyTorch and Amazon SageMaker.

## Quickstart

```bash
pip install -r requirements.txt
python scripts/download_data.py
jupyter lab
```

Then run the notebooks in order:

1. [01_data_exploration.ipynb](notebooks/01_data_exploration.ipynb)
2. [02_local_training.ipynb](notebooks/02_local_training.ipynb)
3. [03_sagemaker_training.ipynb](notebooks/03_sagemaker_training.ipynb)
4. [04_deployment_inference.ipynb](notebooks/04_deployment_inference.ipynb)
5. [05_automated_pipeline.ipynb](notebooks/05_automated_pipeline.ipynb)

## Prerequisites

- Python 3.10+
- AWS credentials configured (`aws configure`) with SageMaker permissions
- An IAM role ARN exported as `SAGEMAKER_ROLE_ARN` (e.g., `arn:aws:iam::123456789012:role/SageMakerExecutionRole`)
- `AWS_REGION` set (defaults to `us-east-1`)


