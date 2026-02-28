"""
experiment_03_ollama.py
-----------------------
Framework : Ollama  (Docker-like layer on top of llama.cpp)
Models    : tinyllama, phi2ollama, qwenollama

What this explores
------------------
Ollama abstracts GGUF management and provides an OpenAI-compatible
local API plus one-command model downloads. Slight overhead vs raw
llama.cpp; much easier developer experience overall.

Two approaches explored:
  A) Python SDK  (ollama library)
  B) REST API    (requests to localhost:11434)

Run
---
    1. Install Ollama: https://ollama.com/download
    2. ollama serve                        (keep running in background)
    3. ollama pull tinyllama               (or use your own GGUF via Modelfile)
    4. python experiments/experiment_03_ollama.py

Prerequisites
-------------
    pip install ollama requests

    To use your own GGUF files (skip re-downloading), create a Modelfile:
        FROM ./tinyllama-q4.gguf
        PARAMETER num_ctx 2048
        PARAMETER temperature 0.7
        PARAMETER top_p 0.9

    Then register it: ollama create tinyllama-local -f Modelfile
"""

import requests
import ollama
from shared_utils import section, timed_generate

# Update these model names to match what `ollama list` shows on your machine
MODELS = {
    "tinyllama": "tinyllama",     # pulled via `ollama pull tinyllama`
    "phi2":      "phi2ollama",    # imported from GGUF via Modelfile
    "qwen":      "qwenollama",    # imported from GGUF via Modelfile
}


def generate_sdk(model: str, prompt: str) -> str:
    """Single-turn chat via the official ollama Python library."""
    response = ollama.chat(
        model=model,
        messages=[{"role": "user", "content": prompt}],
    )
    return response["message"]["content"]


def generate_rest(model: str, prompt: str) -> str:
    """
    Call Ollama directly over HTTP -- no SDK dependency.
    Useful for non-Python integrations or quick curl-style testing.
    """
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
    }
    resp = requests.post("http://localhost:11434/api/chat", json=payload, timeout=120)
    resp.raise_for_status()
    return resp.json()["message"]["content"]


if __name__ == "__main__":
    PROMPT = "Which city is the Eiffel Tower located in?"

    section("Ollama Python SDK")
    sdk_results = {}
    for label, model in MODELS.items():
        try:
            text, elapsed = timed_generate(f"SDK / {label}", generate_sdk, model, PROMPT)
            sdk_results[label] = elapsed
        except Exception as e:
            print(f"  {label} unavailable: {e}\n")

    section("Ollama REST API (tinyllama demo)")
    try:
        timed_generate("REST / tinyllama", generate_rest, MODELS["tinyllama"], PROMPT)
    except Exception as e:
        print(f"  REST call failed: {e}\n")

    section("Inference Time Summary (Ollama SDK / CPU)")
    for name, t in sdk_results.items():
        print(f"  {name:<35} {t:>7.2f}s")

    print("""
Observations (from the article):
  - Comparable to llama.cpp; slight run-to-run variation
  - OpenAI-compatible API makes it easy to drop into existing tooling
  - `ollama pull <model>` is the simplest way to get started
  - Commercial product (free tier) -- check Ollama ToS for production use
""")
