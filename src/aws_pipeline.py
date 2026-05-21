import json
import os
import time
import zipfile
from datetime import datetime
from pathlib import Path

import boto3
from botocore.exceptions import ClientError


def _now_suffix() -> str:
    return datetime.utcnow().strftime("%Y%m%d%H%M%S")


def get_account_id() -> str:
    return boto3.client("sts").get_caller_identity()["Account"]


def ensure_s3_bucket(bucket_name: str, region: str) -> str:
    s3 = boto3.client("s3", region_name=region)
    try:
        if region == "us-east-1":
            s3.create_bucket(Bucket=bucket_name)
        else:
            s3.create_bucket(
                Bucket=bucket_name,
                CreateBucketConfiguration={"LocationConstraint": region},
            )
        print(f"Created S3 bucket: {bucket_name}")
    except ClientError as exc:
        if exc.response["Error"]["Code"] not in ["BucketAlreadyOwnedByYou", "BucketAlreadyExists"]:
            raise
        print(f"Using existing S3 bucket: {bucket_name}")
    return bucket_name


def create_source_archive(source_dir: str | Path, archive_path: str | Path, include_paths: list[str]) -> str:
    source_dir = Path(source_dir).resolve()
    archive_path = Path(archive_path).resolve()
    with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_DEFLATED) as zipf:
        for entry in include_paths:
            source_path = source_dir / entry
            if not source_path.exists():
                continue
            if source_path.is_dir():
                for path in sorted(source_path.rglob("*")):
                    if path.is_file():
                        zipf.write(path, path.relative_to(source_dir))
            else:
                zipf.write(source_path, source_path.relative_to(source_dir))
    return str(archive_path)


def upload_file_to_s3(bucket: str, key: str, filename: str, region: str) -> str:
    s3 = boto3.client("s3", region_name=region)
    s3.upload_file(str(filename), bucket, key)
    uri = f"s3://{bucket}/{key}"
    print(f"Uploaded {filename} to {uri}")
    return uri


def upload_source_archive_to_s3(bucket: str, prefix: str, source_dir: str | Path, region: str) -> str:
    from tempfile import NamedTemporaryFile

    include = ["src", "scripts", "tests", "requirements.txt", "README.md", "notebooks"]
    with NamedTemporaryFile(suffix=".zip", delete=False) as tmp:
        archive_path = Path(tmp.name)
    create_source_archive(source_dir, archive_path, include)
    remote_key = f"{prefix.rstrip('/')}/source.zip"
    try:
        return upload_file_to_s3(bucket, remote_key, archive_path, region)
    finally:
        try:
            archive_path.unlink()
        except OSError:
            pass


def upload_data_prefix_to_s3(bucket: str, prefix: str, data_dir: str | Path, region: str) -> str:
    s3 = boto3.client("s3", region_name=region)
    data_dir = Path(data_dir).resolve()
    uploaded = []
    for path in sorted(data_dir.rglob("*")):
        if path.is_file():
            rel_key = path.relative_to(data_dir)
            key = f"{prefix.rstrip('/')}/{rel_key.as_posix()}"
            s3.upload_file(str(path), bucket, key)
            uploaded.append(key)
    uri = f"s3://{bucket}/{prefix.rstrip('/')}"
    print(f"Uploaded {len(uploaded)} files to {uri}")
    return uri


def _create_role(iam_client, role_name: str, assume_policy: dict, managed_policy_arns: list[str]) -> str:
    try:
        response = iam_client.get_role(RoleName=role_name)
        role_arn = response["Role"]["Arn"]
        print(f"Found existing IAM role: {role_name}")
    except ClientError as exc:
        if exc.response["Error"]["Code"] != "NoSuchEntity":
            raise
        response = iam_client.create_role(
            RoleName=role_name,
            AssumeRolePolicyDocument=json.dumps(assume_policy),
            Description="Managed role for the PyTorch CodePipeline demo",
        )
        role_arn = response["Role"]["Arn"]
        print(f"Created IAM role: {role_name}")

    for policy_arn in managed_policy_arns:
        try:
            iam_client.attach_role_policy(RoleName=role_name, PolicyArn=policy_arn)
        except ClientError as exc:
            if exc.response["Error"]["Code"] != "EntityAlreadyExists":
                raise
    return role_arn


def create_codepipeline_service_role(role_name: str) -> str:
    iam = boto3.client("iam")
    assume_policy = {
        "Version": "2012-10-17",
        "Statement": [
            {
                "Effect": "Allow",
                "Principal": {"Service": "codepipeline.amazonaws.com"},
                "Action": "sts:AssumeRole",
            }
        ],
    }
    policies = [
        "arn:aws:iam::aws:policy/AWSCodePipelineFullAccess",
        "arn:aws:iam::aws:policy/AmazonS3FullAccess",
    ]
    role_arn = _create_role(iam, role_name, assume_policy, policies)
    time.sleep(10)
    return role_arn


def create_codebuild_service_role(role_name: str) -> str:
    iam = boto3.client("iam")
    assume_policy = {
        "Version": "2012-10-17",
        "Statement": [
            {
                "Effect": "Allow",
                "Principal": {"Service": "codebuild.amazonaws.com"},
                "Action": "sts:AssumeRole",
            }
        ],
    }
    policies = [
        "arn:aws:iam::aws:policy/AWSCodeBuildDeveloperAccess",
        "arn:aws:iam::aws:policy/AmazonSageMakerFullAccess",
        "arn:aws:iam::aws:policy/AmazonS3FullAccess",
        "arn:aws:iam::aws:policy/CloudWatchLogsFullAccess",
    ]
    role_arn = _create_role(iam, role_name, assume_policy, policies)
    time.sleep(10)
    return role_arn


def create_codebuild_project(
    project_name: str,
    role_arn: str,
    bucket: str,
    buildspec: str,
    environment_variables: list[dict],
    region: str,
) -> str:
    codebuild = boto3.client("codebuild", region_name=region)
    try:
        response = codebuild.batch_get_projects(names=[project_name])
        if response["projects"]:
            print(f"Found existing CodeBuild project: {project_name}")
            return project_name
    except ClientError:
        pass

    project = codebuild.create_project(
        name=project_name,
        description="Build project for the PyTorch SageMaker pipeline demo.",
        source={
            "type": "CODEPIPELINE",
        },
        artifacts={
            "type": "CODEPIPELINE",
        },
        environment={
            "type": "LINUX_CONTAINER",
            "image": "aws/codebuild/standard:7.0",
            "computeType": "BUILD_GENERAL1_SMALL",
            "environmentVariables": environment_variables,
            "privilegedMode": False,
        },
        serviceRole=role_arn,
        timeoutInMinutes=60,
        buildSpec=buildspec,
    )
    print(f"Created CodeBuild project: {project_name}")
    return project_name


def create_codepipeline(
    pipeline_name: str,
    role_arn: str,
    bucket: str,
    source_key: str,
    build_project_train: str,
    build_project_deploy: str,
    region: str,
) -> str:
    client = boto3.client("codepipeline", region_name=region)
    try:
        response = client.get_pipeline(name=pipeline_name)
        print(f"Found existing CodePipeline: {pipeline_name}")
        return pipeline_name
    except ClientError as exc:
        if exc.response["Error"]["Code"] != "PipelineNotFoundException":
            raise

    pipeline_definition = {
        "pipeline": {
            "name": pipeline_name,
            "roleArn": role_arn,
            "artifactStore": {
                "type": "S3",
                "location": bucket,
            },
            "stages": [
                {
                    "name": "Source",
                    "actions": [
                        {
                            "name": "Source",
                            "actionTypeId": {
                                "category": "Source",
                                "owner": "AWS",
                                "provider": "S3",
                                "version": "1",
                            },
                            "configuration": {
                                "S3Bucket": bucket,
                                "S3ObjectKey": source_key,
                                "PollForSourceChanges": "false",
                                "Extract": "true",
                            },
                            "outputArtifacts": [{"name": "SourceArtifact"}],
                            "runOrder": 1,
                        }
                    ],
                },
                {
                    "name": "Train",
                    "actions": [
                        {
                            "name": "TrainAndTest",
                            "actionTypeId": {
                                "category": "Build",
                                "owner": "AWS",
                                "provider": "CodeBuild",
                                "version": "1",
                            },
                            "configuration": {
                                "ProjectName": build_project_train,
                            },
                            "inputArtifacts": [{"name": "SourceArtifact"}],
                            "outputArtifacts": [{"name": "BuildArtifact"}],
                            "runOrder": 1,
                        }
                    ],
                },
                {
                    "name": "Deploy",
                    "actions": [
                        {
                            "name": "DeployEndpoint",
                            "actionTypeId": {
                                "category": "Build",
                                "owner": "AWS",
                                "provider": "CodeBuild",
                                "version": "1",
                            },
                            "configuration": {
                                "ProjectName": build_project_deploy,
                            },
                            "inputArtifacts": [{"name": "BuildArtifact"}],
                            "runOrder": 1,
                        }
                    ],
                },
            ],
        }
    }
    client.create_pipeline(**pipeline_definition)
    print(f"Created CodePipeline: {pipeline_name}")
    return pipeline_name


def start_pipeline_execution(pipeline_name: str, region: str) -> str:
    client = boto3.client("codepipeline", region_name=region)
    response = client.start_pipeline_execution(name=pipeline_name)
    execution_id = response["pipelineExecutionId"]
    print(f"Started pipeline execution: {execution_id}")
    return execution_id


def wait_for_pipeline_execution(pipeline_name: str, execution_id: str, region: str, poll_seconds: int = 30) -> dict:
    client = boto3.client("codepipeline", region_name=region)
    while True:
        response = client.get_pipeline_execution(
            pipelineName=pipeline_name,
            pipelineExecutionId=execution_id,
        )
        status = response["pipelineExecution"]["status"]
        print(f"Pipeline status: {status}")
        if status in {"Succeeded", "Failed", "Stopped"}:
            return response["pipelineExecution"]
        time.sleep(poll_seconds)
