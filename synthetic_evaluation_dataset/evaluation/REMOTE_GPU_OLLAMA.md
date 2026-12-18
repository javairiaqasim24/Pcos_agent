# Remote NVIDIA GPU with Ollama

Install Ollama on the GPU host and choose a model only through the environment:

```bash
export PCOS_LLM_MODEL=gemma3:12b   # 1b, 4b, 12b, or 27b
export PCOS_LLM_BASE_URL=http://127.0.0.1:11434
ollama pull "$PCOS_LLM_MODEL"
ollama serve
nvidia-smi
```

Copy only `model_inputs/` to the inference job. Keep the remaining folders on the scoring host. Capture `ollama show "$PCOS_LLM_MODEL"` and `ollama ps` with the results. Larger variants need more GPU memory; Ollama may split work between GPU and CPU when a model does not fit entirely in VRAM.
