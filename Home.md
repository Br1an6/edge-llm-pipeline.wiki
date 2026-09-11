# Edge LLM Pipeline - Wiki & Operations Playbooks

Welcome to the **Edge LLM Pipeline** documentation and operations playbooks.

This wiki provides practical, copy-paste playbooks for training, quantizing, evaluating, and serving memory-efficient Large Language Models on consumer and enterprise NVIDIA hardware.

---

## 📚 Playbook Index

### 1. [Local GPU Quickstart Playbook](Playbook-Local-GPU-Quickstart)
* **Target Audience**: Developers with consumer GPUs (e.g. RTX 3060, RTX 4060/4070/4080/4090, laptop GPUs).
* **Highlights**: Zero cloud dependencies, no Hugging Face login needed, runs end-to-end under 2 GB VRAM in minutes.

### 2. [Production Cloud Pipeline Playbook](Playbook-Production-Cloud-Pipeline)
* **Target Audience**: MLOps engineers deploying to AWS EC2 (A10G, A100, L4) with private S3 dataset storage.
* **Highlights**: S3 chunked ingestion, ETag integrity checks, gated models (`Meta-Llama-3-8B-Instruct`), production batching.

### 3. [vLLM Edge Serving Playbook](Playbook-vLLM-Edge-Serving)
* **Target Audience**: Backend engineers deploying quantized 4-bit AWQ models as high-throughput REST APIs.
* **Highlights**: Docker containerization, OpenAI-compatible `/v1/chat/completions`, latency tuning, streaming client integration.

### 4. [Troubleshooting & FAQ](Playbook-Troubleshooting-FAQ)
* **Highlights**: Solutions for CUDA OOM, tokenizer fork warnings, AutoAWQ kernel compilation, and Hugging Face authentication.

---

## ⚡ High-Level Workflow

```mermaid
flowchart LR
    A[Data Ingestion] --> B[QLoRA 4-bit Fine-Tuning]
    B --> C[LoRA Merge & AutoAWQ]
    C --> D[Benchmark & TTFT Eval]
    D --> E[vLLM Docker Serving]
```

## 🛠️ Quick Commands Cheat Sheet

| Task | Command |
| :--- | :--- |
| **Run Unit Tests** | `make test` or `pytest tests/ -v` |
| **Run Local Pipeline** | `python -m src.training.train_qlora --config configs/pipeline_config.local.yaml` |
| **Quantize Model** | `python -m src.quantization.quantize_awq --config configs/pipeline_config.local.yaml` |
| **Benchmark Latency** | `python -m src.evaluation.evaluate_model --config configs/pipeline_config.local.yaml` |
| **Launch vLLM Container** | `make docker-run` |
