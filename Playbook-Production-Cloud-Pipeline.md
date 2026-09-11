# Playbook: Production Cloud Pipeline (AWS + Llama 3)

This playbook covers running the automated pipeline on cloud GPU instances (AWS EC2 `g5.2xlarge`, `g6.2xlarge`, or A100/L4 instances) using Amazon S3 for training dataset ingestion and Meta Llama 3 as the base model.

---

## 1. Cloud Instance Hardware Sizing

| Instance Type | GPU | VRAM | Base Model Target |
| :--- | :--- | :--- | :--- |
| **g5.xlarge / g5.2xlarge** | 1x NVIDIA A10G | 24 GB | Llama-3-8B-Instruct (Full QLoRA + AWQ) |
| **g6.2xlarge** | 1x NVIDIA L4 | 24 GB | Llama-3-8B-Instruct (Full QLoRA + AWQ) |
| **p4d.24xlarge** | 8x NVIDIA A100 | 40/80 GB | Large-scale multi-adapter fine-tuning |

---

## 2. Credentials & Environment Configuration

### A. Hugging Face Access Token
Meta Llama 3 is a gated model. Request access on [Hugging Face Meta-Llama-3-8B-Instruct](https://huggingface.co/meta-llama/Meta-Llama-3-8B-Instruct) and generate a Read token.

### B. AWS S3 IAM Policy
Your instance IAM role or access keys require `s3:GetObject` permissions on the dataset bucket:

```json
{
  "Version": "2012-10-17",
  "Statement": [
    {
      "Effect": "Allow",
      "Action": ["s3:GetObject", "s3:HeadObject"],
      "Resource": "arn:aws:s3:::my-ml-pipeline-bucket/datasets/*"
    }
  ]
}
```

### C. Populate `.env`
```bash
cp .env.example .env
```
Edit `.env`:
```bash
HF_TOKEN=hf_your_actual_huggingface_token
AWS_ACCESS_KEY_ID=AKIAIOSFODNN7EXAMPLE
AWS_SECRET_ACCESS_KEY=wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY
AWS_DEFAULT_REGION=us-east-1
CUDA_VISIBLE_DEVICES=0
```

Load environment variables:
```bash
set -a && source .env && set +a
```

---

## 3. Configure Production Hyperparameters

Review [`configs/pipeline_config.yaml`](configs/pipeline_config.yaml):

```yaml
data_ingestion:
  s3_bucket: "my-ml-pipeline-bucket"
  s3_train_prefix: "datasets/train.jsonl"
  s3_test_prefix: "datasets/test.jsonl"
  local_data_dir: "data"

training:
  base_model_name_or_path: "meta-llama/Meta-Llama-3-8B-Instruct"
  num_train_epochs: 3
  max_seq_length: 2048
  per_device_train_batch_size: 2
  gradient_accumulation_steps: 8
  learning_rate: 2.0e-4

quantization:
  base_model_name_or_path: "meta-llama/Meta-Llama-3-8B-Instruct"
  awq:
    w_bit: 4
    q_group_size: 128
    version: "GEMM"
    fuse_layers: true
    calibration_samples: 128
    calibration_seqlen: 2048
```

---

## 4. Run the Full Pipeline

### Method A: Single Command Execution
Run the bash runner which executes all 4 stages with strict validation:
```bash
make pipeline
# OR
./scripts/run_pipeline.sh configs/pipeline_config.yaml
```

### Method B: Individual Stages with `make`
```bash
# 1. Download datasets from S3 with MD5 integrity verification
make ingest

# 2. QLoRA fine-tuning with 4-bit NF4 and Paged AdamW
make train

# 3. Merge adapters & quantize to 4-bit AWQ with layer fusion
make quantize

# 4. Profile TTFT, throughput, and generation quality
make evaluate
```

---

## 5. Pipeline Artifacts

Upon completion:
* **Adapters**: `models/qlora_adapter/`
* **AWQ Model**: `models/quantized_awq/`
* **Performance Reports**: `reports/benchmark_report.md` and `reports/benchmark_report.json`
