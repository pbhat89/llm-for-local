"""
experiment_02_llamacpp.py
-------------------------
Framework : llama-cpp-python  (Python bindings for llama.cpp)
Models    : Phi-2, Qwen2-1.5B, TinyLlama  -- all in GGUF format

What this explores
------------------
llama.cpp uses 4-bit quantised GGUF weights and a highly optimised
C++ inference engine. The result: near-real-time generation on a
plain laptop CPU with much lower memory use than FP32 Transformers.

Sub-experiments:
  A) Python API via llama-cpp-python
  B) CLI server launch instructions printed to console

Run
---
    python experiments/experiment_02_llamacpp.py

Prerequisites
-------------
    pip install llama-cpp-python

    You need GGUF files. Two options:
    Option A -- Download a pre-quantised GGUF from HuggingFace (search "<model> GGUF")
    Option B -- Convert HF weights you already have:
                git clone https://github.com/ggerganov/llama.cpp
                pip install -r llama.cpp/requirements.txt
                python llama.cpp/convert_hf_to_gguf.py ./models/hf/tinyllama \
                       --outfile ./models/gguf/tinyllama-q4.gguf --outtype q4_0
"""

from pathlib import Path
from llama_cpp import Llama
from shared_utils import section, timed_generate

# ── 1. Point to your GGUF files ───────────────────────────────────────────────
GGUF_DIR = Path("./models/gguf")

MODELS = {
    "phi-2":      GGUF_DIR / "phi-2-q4.gguf",
    "qwen2-1.5b": GGUF_DIR / "qwen2-1.5b-q4.gguf",
    "tinyllama":  GGUF_DIR / "tinyllama-q4.gguf",
}

# Qwen2 has a larger context window; others kept at 2048 to save RAM
CTX = {"phi-2": 2048, "qwen2-1.5b": 8192, "tinyllama": 2048}


def load_models():
    loaded = {}
    for name, path in MODELS.items():
        if not path.exists():
            print(f"  GGUF not found: {path}  -- skipping {name}")
            continue
        print(f"Loading {name} ...")
        loaded[name] = Llama(
            model_path=str(path),
            n_ctx=CTX[name],
            verbose=False,
            # n_gpu_layers=-1,  # Uncomment to offload all layers to GPU
        )
    return loaded


def generate(llm: Llama, prompt: str, max_tokens: int = 64) -> str:
    out = llm(prompt, max_tokens=max_tokens, echo=False)
    return out["choices"][0]["text"].strip()


if __name__ == "__main__":
    PROMPT = "Q: Which city is the Eiffel Tower located in?\nA:"

    section("Loading GGUF models")
    models = load_models()

    results = {}
    for name, llm in models.items():
        section(f"llama.cpp - {name}")
        text, elapsed = timed_generate(name, generate, llm, PROMPT)
        results[name] = elapsed

    section("Inference Time Summary (llama.cpp / GGUF / CPU)")
    for name, t in results.items():
        print(f"  {name:<35} {t:>7.2f}s")

    section("Bonus -- llama.cpp built-in HTTP server (CLI)")
    print("""
Build llama.cpp from source, then:

  llama-server -m ./models/gguf/tinyllama-q4.gguf --port 8080

Opens a chat UI at http://127.0.0.1:8080 and an OpenAI-compatible API:

  curl http://127.0.0.1:8080/v1/chat/completions \
       -H "Content-Type: application/json" \
       -d '{"model":"tinyllama","messages":[{"role":"user","content":"Hello!"}]}'
""")
    print("""
Observations (from the article):
  - Much faster than HF Transformers on CPU -- near real-time
  - Lower memory footprint (4-bit GGUF vs FP32)
  - Requires GGUF format; one-time conversion step
  - More manual control (context length, max_tokens) -- more power, more setup
""")
