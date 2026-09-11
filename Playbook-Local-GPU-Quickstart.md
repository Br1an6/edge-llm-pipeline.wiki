# Playbook: Local GPU Quickstart (Consumer NVIDIA RTX)

This playbook walks you through running the entire pipeline locally on a workstation or laptop with an NVIDIA GPU (RTX 3060, 4060, 4070, etc.) without requiring an AWS account, S3 bucket, or Hugging Face access token.

---

## 1. Prerequisites

* **NVIDIA GPU**: RTX 3060 (6GB/12GB), RTX 4060+, or any CUDA Compute Capability $\ge 8.0$.
* **NVIDIA Drivers**: Version 535+ installed (`nvidia-smi`).
* **Python**: 3.10 – 3.12 with `venv`.

---

## 2. Environment Setup

```bash
# 1. Create and activate a Python virtual environment
python3 -m venv .venv
source .venv/bin/activate

# 2. Install PyTorch with CUDA 12 support
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124

# 3. Install pipeline requirements
pip install -r requirements.txt
```

---

## 3. Create Sample Local Datasets

Create small mock datasets in `data/` so you can test the pipeline without an S3 connection:

```bash
mkdir -p data

# Create training samples
cat << 'EOF' > data/train.jsonl
{"text": "<|im_start|>user\nWhat is model quantization?<|im_end|>\n<|im_start|>assistant\nQuantization compresses model weights from FP16 to lower-bit precision (like INT4) to save VRAM and increase inference speed.<|im_end|>"}
{"text": "<|im_start|>user\nWhat is QLoRA fine-tuning?<|im_end|>\n<|im_start|>assistant\nQLoRA freezes the base model in 4-bit NF4 precision and trains lightweight LoRA adapter parameters.<|im_end|>"}
{"text": "<|im_start|>user\nExplain activation-aware weight quantization (AWQ).<|im_end|>\n<|im_start|>assistant\nAWQ protects the top 1% most salient weight channels based on activations to minimize perplexity loss in 4-bit mode.<|im_end|>"}
EOF

# Create testing samples
cat << 'EOF' > data/test.jsonl
{"text": "<|im_start|>user\nExplain AWQ compression.<|im_end|>\n\nResponse:\nAWQ preserves salient weights based on activation distributions for accurate 4-bit quantization."}
{"text": "<|im_start|>user\nWhat is vLLM?<|im_end|>\n\nResponse:\nvLLM is a high-throughput LLM serving engine featuring PagedAttention."}
EOF
```

---

## 4. Run the Pipeline Stages

The local configuration uses the ungated model `Qwen/Qwen2.5-0.5B-Instruct` which downloads in seconds without login credentials.

### Stage A: QLoRA Fine-Tuning
```bash
python -m src.training.train_qlora --config configs/pipeline_config.local.yaml
```
* **Memory usage**: ~1.1 GB VRAM
* **Execution time**: ~10–30 seconds
* **Output**: `models/qlora_adapter/`

### Stage B: LoRA Merge & 4-bit AWQ Quantization
```bash
python -m src.quantization.quantize_awq --config configs/pipeline_config.local.yaml
```
* **Memory usage**: ~1.5 GB VRAM
* **Execution time**: ~1–2 minutes (quantizes all 24 transformer layers)
* **Output**: `models/quantized_awq/` (contains `model.safetensors`, tokenizer, and config)

### Stage C: Latency & Throughput Benchmark
```bash
python -m src.evaluation.evaluate_model --config configs/pipeline_config.local.yaml
```
* **Output Reports**:
  * Human-readable: `reports/benchmark_report.md`
  * JSON metrics: `reports/benchmark_report.json`

---

## 5. Expected Benchmark Output Example (RTX 3060)

```text
==================================================================
Model Path: models/quantized_awq
Device: cuda (RTX 3060 12GB)
Peak VRAM Consumed: 0.44 GB
Avg Time-To-First-Token (TTFT): 24.72 ms
Average Generation Throughput: 43.44 tokens/sec
==================================================================
```
