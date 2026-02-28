# Running Language Models Locally — Experiment Repository

> Companion code for the Medium article  
> **"Running Language Models Locally: A Framework and UI Comparison"**  
> by [Prateek Bhatnagar](https://medium.com/data-science-collective/running-language-models-locally-a-framework-and-ui-comparison-d55ef813bf71)

This repo lets you reproduce every code snippet from the article, swap in your
own models, and tweak parameters — without any production boilerplate.

---

## What the Article Covers

| # | Framework | Format | Best For |
|---|-----------|--------|----------|
| 1 | **Hugging Face Transformers** | PyTorch FP32 | Broadest model support, easy API |
| 2 | **llama.cpp** (llama-cpp-python) | GGUF 4-bit | Fastest CPU inference |
| 3 | **Ollama** | GGUF via llama.cpp | Easiest setup, OpenAI-compatible API |
| 4 | **LitGPT** | PyTorch safetensors | Fine-tuning / training experiments |
| 5 | **GPT4All** | GGUF | Desktop GUI, zero-code usage |

Models tested: **Phi-2** (2.7B), **Qwen2-1.5B**, **TinyLlama-1.1B**  
Test hardware: ThinkPad Gen 12, i7 Ultra, 32 GB RAM, **no GPU**

---

## Repository Structure

```
local-llm-experiments/
├── README.md
├── requirements.txt
├── .gitignore
├── experiments/
│   ├── shared_utils.py              # timing helpers shared by all scripts
│   ├── experiment_01_huggingface.py # HF Transformers + model download
│   ├── experiment_02_llamacpp.py    # llama-cpp-python + CLI server tips
│   ├── experiment_03_ollama.py      # Ollama SDK + REST API
│   ├── experiment_04_litgpt.py      # LitGPT / Lightning AI
│   └── experiment_05_benchmark.py  # side-by-side timing comparison
├── notebooks/
│   └── exploration.ipynb            # interactive walkthrough of all frameworks
└── notes.md                         # observations, gotchas, further reading
```

---

## Quick Start

```bash
git clone https://github.com/<your-handle>/local-llm-experiments
cd local-llm-experiments
pip install -r requirements.txt
```

### Experiment 1 — HuggingFace Transformers

```bash
# Models download automatically on first run (~2–10 min)
python experiments/experiment_01_huggingface.py
```

### Experiment 2 — llama.cpp

```bash
# You need GGUF files first. Easiest: download a pre-quantised GGUF from
# HuggingFace (search for "<model name> GGUF Q4").
# Or convert from HF weights:
#   python llama.cpp/convert_hf_to_gguf.py ./models/hf/tinyllama #          --outfile ./models/gguf/tinyllama-q4.gguf --outtype q4_0
python experiments/experiment_02_llamacpp.py
```

### Experiment 3 — Ollama

```bash
# Install Ollama from https://ollama.com/download, then:
ollama serve                   # keep running in a second terminal
ollama pull tinyllama
python experiments/experiment_03_ollama.py
```

### Experiment 4 — LitGPT

```bash
litgpt download TinyLlama/TinyLlama-1.1B-Chat-v1.0
litgpt download microsoft/phi-2
python experiments/experiment_04_litgpt.py
```

### Experiment 5 — Cross-Framework Benchmark

```bash
# Runs whatever frameworks are installed; skips others gracefully
python experiments/experiment_05_benchmark.py
```

---

## Model Storage Layout

```
models/                    # git-ignored
├── hf/                    # HuggingFace / LitGPT weights
│   ├── phi-2/
│   ├── qwen2-1.5b/
│   └── tinyllama/
└── gguf/                  # llama.cpp / Ollama GGUF files
    ├── phi-2-q4.gguf
    ├── qwen2-1.5b-q4.gguf
    └── tinyllama-q4.gguf
```

> Model files are large — never commit them to git. The `.gitignore` excludes them.

---

## Key Takeaways

- **GGUF + llama.cpp** is the fastest path on CPU — 3–5x faster than FP32 HF models
- **Ollama** trades a tiny bit of speed for a much simpler developer experience
- **HuggingFace Transformers** has the widest model selection; needs GPU for larger models
- **LitGPT** is best for fine-tuning, not raw CPU inference
- **GPT4All** needs zero code — point it at a GGUF folder and chat via a desktop GUI

---

## References

- llama.cpp: https://github.com/ggml-org/llama.cpp
- Ollama: https://ollama.com
- LitGPT: https://github.com/Lightning-AI/litgpt
- GPT4All: https://docs.gpt4all.io
- Original article: https://medium.com/data-science-collective/running-language-models-locally-a-framework-and-ui-comparison-d55ef813bf71
