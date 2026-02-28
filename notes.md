# Notes & Observations

Personal notes from running the experiments (companion to the Medium article).

---

## Inference Time (CPU only — ThinkPad Gen 12, i7 Ultra, 32 GB RAM)

| Framework       | Model       | Time (approx) | Notes                              |
|-----------------|-------------|---------------|------------------------------------|
| HuggingFace     | TinyLlama   | ~9 s          | FP32 weights                       |
| HuggingFace     | Phi-2       | ~12 s         | FP32 weights                       |
| HuggingFace     | Qwen2-1.5B  | ~12 s         | FP32 weights                       |
| llama.cpp       | TinyLlama   | ~2–3 s        | Q4_0 GGUF — big speedup            |
| llama.cpp       | Phi-2       | ~3–4 s        | Q4_0 GGUF                          |
| Ollama          | TinyLlama   | ~3–5 s        | Small overhead vs raw llama.cpp    |
| LitGPT          | TinyLlama   | slower        | CPU is not its sweet spot           |

---

## Model Quality Notes

- SLMs at 1–3B parameters often "carry training tokens along" and return verbose
  context instead of a direct answer.
- Chat / Instruct model variants are noticeably better at following prompts than
  base text-completion models.
- For simple factual Q&A, TinyLlama-Chat gave cleaner answers than Phi-2 base.

---

## GGUF Conversion Gotchas

- You need CMake to build llama.cpp from source.
- On Windows: install Visual Studio Build Tools, then `cmake --build . --config Release`.
- `convert_hf_to_gguf.py` requires `sentencepiece` and sometimes `protobuf`.
- Q4_0 = fastest + smallest. Q8_0 = higher quality but ~2x the file size.

---

## Ollama Modelfile Template

```
FROM ./tinyllama-q4.gguf
PARAMETER num_ctx 2048
PARAMETER temperature 0.7
PARAMETER top_p 0.9
```

Register it: `ollama create my-tinyllama -f Modelfile`

---

## Tools Worth Exploring Next

| Tool       | What it adds                                          |
|------------|-------------------------------------------------------|
| LM Studio  | GUI + supports more formats than just GGUF            |
| Jan.ai     | Open-source ChatGPT-like desktop app                  |
| Llamafile  | Single executable -- model + runtime bundled together |
| Dify       | Agentic workflows + RAG + model management            |

---

## Further Reading

- llama.cpp Python examples: https://medium.com/@aleksej.gudkov/llama-cpp-python-examples-a-guide-to-using-llama-models-with-python-1df9ba7a5fcd
- Flash Attention 2: https://princeton-nlp.github.io/flash-atttention-2/
- CPU vs GPU speed test: https://dev.to/maximsaplin/running-local-llms-cpu-vs-gpu-a-quick-speed-test-2cjn
- Top local LLM tools: https://apidog.com/blog/top-llm-local-tools/
