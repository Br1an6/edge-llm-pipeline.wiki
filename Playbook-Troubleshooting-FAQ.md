# Playbook: Troubleshooting & FAQ

Quick solutions for common runtime, quantization, and serving issues.

---

## 1. CUDA Out of Memory (OOM) Errors

### During QLoRA Fine-Tuning
**Symptom**: `torch.cuda.OutOfMemoryError: CUDA out of memory.`
* **Solution 1**: Reduce batch size to `per_device_train_batch_size: 1` in your config.
* **Solution 2**: Increase `gradient_accumulation_steps` (e.g. 4 or 8) to maintain the effective batch size without consuming more VRAM.
* **Solution 3**: Lower `max_seq_length` from `2048` to `1024` or `512`.
* **Solution 4**: Ensure gradient checkpointing is enabled (`gradient_checkpointing: true` in config).

### During vLLM Serving
**Symptom**: `RuntimeError: Engine failed to allocate KV cache.`
* **Solution**: Lower `gpu_memory_utilization` in config from `0.90` to `0.75` or `0.80` to leave memory for other system processes.

---

## 2. Hugging Face Authentication / Gated Model Errors

**Symptom**: `OSError: You are trying to access a gated repo...` or `401 Unauthorized`.
* **Solution**:
  1. Accept license terms on Hugging Face for the model (e.g. [Meta Llama 3](https://huggingface.co/meta-llama/Meta-Llama-3-8B-Instruct)).
  2. Set your Hugging Face token in `.env` or shell:
     ```bash
     export HF_TOKEN="hf_your_token_here"
     ```
  3. Or run `huggingface-cli login`.
  4. For testing without an account, switch to [`configs/pipeline_config.local.yaml`](configs/pipeline_config.local.yaml) which uses the ungated `Qwen/Qwen2.5-0.5B-Instruct` model.

---

## 3. AutoAWQ Quantization Issues

### `torch.cat(): expected a non-empty list of Tensors`
**Cause**: The calibration dataset has fewer total tokens than `calibration_seqlen * calibration_samples`.
* **Solution**: The pipeline's [`src/quantization/quantize_awq.py`](src/quantization/quantize_awq.py) automatically tokenizes and cycles text into fixed-length blocks. Ensure `calibration_seqlen` (e.g. 512) and `calibration_samples` (e.g. 8) are set in your config.

### Missing AutoAWQ CUDA Kernels
**Symptom**: `UserWarning: Skipping fusing modules because AWQ extension is not installed.`
* **Solution**: Install build tools so CUDA kernels compile:
  ```bash
  sudo apt-get install -y build-essential cmake ninja-build
  pip install --no-build-isolation autoawq
  ```

---

## 4. Tokenizer Parallelism Deadlock Warnings

**Symptom**: `The current process just got forked, after parallelism has already been used...`
* **Solution**: Set environment variable before running scripts:
  ```bash
  export TOKENIZERS_PARALLELISM=false
  ```
  *(Already configured in `.env.example`)*

---

## 5. S3 Checksum or Download Failures

**Symptom**: `S3DownloadError: Integrity check failed...`
* **Cause**: Downloaded file byte hash does not match S3 ETag.
* **Solution**:
  * Check network stability.
  * If using multipart uploads in S3, verify the ETag contains a hyphen (`-`); multipart uploads bypass strict single-part MD5 comparisons automatically.
  * Verify AWS credentials have `s3:GetObject` and `s3:HeadObject` permissions.
