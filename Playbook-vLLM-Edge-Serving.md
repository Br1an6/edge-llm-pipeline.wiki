# Playbook: vLLM Edge Serving & REST API

This playbook describes how to containerize the final 4-bit AWQ model and serve it using **vLLM** with high-throughput PagedAttention and OpenAI-compatible REST endpoints.

---

## 1. Overview & Architecture

vLLM provides:
* **PagedAttention**: Eliminates KV cache memory fragmentation, allowing concurrent request batches without OOM.
* **Native AWQ Kernel Execution**: W4A16 GEMM kernels run directly on GPU tensor cores.
* **OpenAI Protocol**: Compatible with existing tools (LangChain, LlamaIndex, LiteLLM, curl, Python SDK).

---

## 2. Container Build & Run

### Step 1: Build the Docker Image
The `Dockerfile` packages the model located at `models/quantized_awq/`:

```bash
make docker-build
# OR manually:
docker build -t edge-llm-awq:latest .
```

### Step 2: Run the Container
Launch the container with GPU pass-through:

```bash
make docker-run
# OR manually:
docker run --gpus all \
  -p 8000:8000 \
  --ipc=host \
  --name edge_llm_service \
  --rm edge-llm-awq:latest
```

---

## 3. Querying the OpenAI-Compatible Endpoint

### A. Health Check
```bash
curl http://localhost:8000/health
```

### B. List Available Models
```bash
curl http://localhost:8000/v1/models
```

### C. Chat Completion (cURL)
```bash
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "/models/quantized_awq",
    "messages": [
      {"role": "system", "content": "You are a concise technical assistant."},
      {"role": "user", "content": "Explain how AWQ saves GPU VRAM."}
    ],
    "max_tokens": 128,
    "temperature": 0.2
  }'
```

### D. Streaming Chat Completion (Python SDK)
```python
from openai import OpenAI

client = OpenAI(
    base_url="http://localhost:8000/v1",
    api_key="none",  # Local endpoint does not require an API key
)

response = client.chat.completions.create(
    model="/models/quantized_awq",
    messages=[
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "How do quantized models run on edge devices?"},
    ],
    stream=True,
    max_tokens=150,
)

for chunk in response:
    content = chunk.choices[0].delta.content
    if content:
        print(content, end="", flush=True)
print()
```

---

## 4. Performance Tuning for Edge Deployments

In [`configs/pipeline_config.yaml`](configs/pipeline_config.yaml#L84-L91), adjust serving parameters:

* **`gpu_memory_utilization`**:
  * Default `0.90` reserves 90% of GPU VRAM for model weights and KV cache.
  * For shared or desktop machines (e.g. RTX 3060 running a GUI), set to `0.75` or `0.80` to prevent Xorg/Wayland memory contention.
* **`max_model_len`**:
  * Limit context window (e.g. `2048` or `4096`) to cap KV cache pre-allocation.
