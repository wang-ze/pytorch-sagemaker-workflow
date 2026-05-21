# PyTorch + SageMaker End-to-End ML Workflow

This workspace contains an end-to-end machine learning workflow built with **PyTorch** as the framework and **Amazon SageMaker** as the training/deployment platform. The workflow uses the **CIFAR-10** image classification dataset (loaded via `torchvision`) as a representative sample task.

## Goal

Demonstrate the full ML lifecycle on SageMaker:
1. Data exploration and preprocessing
2. Local prototyping of a PyTorch CNN
3. Remote training on a managed SageMaker training job (PyTorch DLC)
4. Model deployment to a real-time SageMaker endpoint
5. Inference / invocation against the deployed endpoint

## Repository layout

```
pytorch-sagemaker-workflow/
├── CLAUDE.md                         # this file
├── README.md                         # quickstart for humans
├── requirements.txt                  # local dependencies (notebooks/dev)
├── src/                              # SageMaker training/inference entry points
│   ├── model.py                      # CNN architecture (importable)
│   ├── train.py                      # SageMaker PyTorch training entry point
│   ├── inference.py                  # SageMaker inference handlers
│   ├── data_utils.py                 # dataset loading / transforms
│   └── requirements.txt              # deps installed inside SageMaker container
├── notebooks/
│   ├── 01_data_exploration.ipynb     # inspect CIFAR-10, visualize samples
│   ├── 02_local_training.ipynb       # train the model locally for sanity check
│   ├── 03_sagemaker_training.ipynb   # launch a managed SageMaker training job
│   └── 04_deployment_inference.ipynb # deploy endpoint and run predictions
├── scripts/
│   └── download_data.py              # one-shot dataset download for offline use
├── tests/
│   └── test_model.py                 # smoke tests for the model + data pipeline
└── data/                             # downloaded CIFAR-10 (gitignored)
```

## Conventions

- **Framework version**: PyTorch 2.x. SageMaker container is `pytorch` framework_version `2.1` or newer with `py310`.
- **Entry-point contract**: `src/train.py` must be self-contained — it parses SageMaker env vars (`SM_MODEL_DIR`, `SM_CHANNEL_TRAIN`, `SM_CHANNEL_TEST`, `SM_NUM_GPUS`) and writes the final model to `SM_MODEL_DIR`.
- **Inference contract**: `src/inference.py` implements the four-function SageMaker handler API (`model_fn`, `input_fn`, `predict_fn`, `output_fn`).
- **Local sanity first**: Always run `notebooks/02_local_training.ipynb` end-to-end on a tiny subset before launching a SageMaker job — saves cost and catches script errors fast.
- **Region/role**: Notebooks read `SAGEMAKER_ROLE_ARN` and `AWS_REGION` from env vars; do not hardcode account IDs.

## Running the workflow

1. **Local setup**
   ```bash
   pip install -r requirements.txt
   python scripts/download_data.py     # downloads CIFAR-10 into ./data
   ```
2. **Explore**: open `notebooks/01_data_exploration.ipynb`.
3. **Sanity-check locally**: `notebooks/02_local_training.ipynb` (2–3 epochs on CPU is fine).
4. **Train on SageMaker**: `notebooks/03_sagemaker_training.ipynb` — uploads data to S3 and launches a `PyTorch` estimator with `instance_type='ml.g4dn.xlarge'` (or `ml.m5.large` for CPU smoke).
5. **Deploy + invoke**: `notebooks/04_deployment_inference.ipynb` deploys the trained artifact to an endpoint and posts a sample image.
6. **Clean up**: every deployment notebook ends with `predictor.delete_endpoint()` to avoid runaway costs.

## What this workflow intentionally does NOT do

- No hyperparameter tuning job (kept for follow-up)
- No multi-GPU / distributed training (single-instance to keep the demo readable)
- No CI/CD or MLOps pipeline (notebooks only, not Step Functions / SageMaker Pipelines)
- A new notebook now demonstrates how to provision an AWS CodePipeline pipeline for training and deployment automation.
- No production-grade monitoring / model registry integration

These are natural extensions and can be layered on top.

## Cost reminder

SageMaker training instances and real-time endpoints are billed per second they are running. Always:
- shut down endpoints with `delete_endpoint()` when done
- check the SageMaker console for stray training jobs / endpoints
- prefer `ml.m5.large` for smoke tests; only step up to GPU when actually iterating
