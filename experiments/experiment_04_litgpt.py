"""
experiment_04_litgpt.py
-----------------------
Framework : LitGPT  (Lightning AI)
Models    : TinyLlama-1.1B-Chat, Phi-2

What this explores
------------------
LitGPT provides clean from-scratch PyTorch implementations of popular
open models. It is primarily GPU-oriented -- CPU-only inference is
slower than llama.cpp but LitGPT integrates deeply with PyTorch and
is the better choice for fine-tuning or training experiments.

Run
---
    pip install litgpt
    litgpt download TinyLlama/TinyLlama-1.1B-Chat-v1.0
    litgpt download microsoft/phi-2
    python experiments/experiment_04_litgpt.py

Prerequisites
-------------
    pip install litgpt
    GPU recommended; on CPU expect slower generation than llama.cpp.
    Models land in ./checkpoints/ by default.
"""

from litgpt import LLM
from shared_utils import section, timed_generate

# Paths created by `litgpt download`
CHECKPOINTS = {
    "tinyllama": "checkpoints/TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    "phi-2":     "checkpoints/microsoft/phi-2",
}


def generate(llm: LLM, prompt: str, max_new_tokens: int = 100) -> str:
    return llm.generate(prompt, max_new_tokens=max_new_tokens)


if __name__ == "__main__":
    PROMPT = "Q: Which city is the Eiffel Tower located in?\nA:"
    results = {}

    for name, ckpt in CHECKPOINTS.items():
        section(f"LitGPT - {name}")
        try:
            print(f"Loading {name} from {ckpt} ...")
            llm = LLM.load(ckpt)
            text, elapsed = timed_generate(name, generate, llm, PROMPT)
            results[name] = elapsed
            del llm  # free RAM before loading the next model
        except Exception as e:
            print(f"  Could not load {name}: {e}\n")

    section("Inference Time Summary (LitGPT / CPU)")
    for name, t in results.items():
        print(f"  {name:<35} {t:>7.2f}s")

    print("""
Observations (from the article):
  - LitGPT is designed for GPU -- CPU performance lags behind llama.cpp
  - Best used for fine-tuning experiments, not raw CPU inference
  - Deep PyTorch integration: easy to inspect internals, add custom layers
  - Flash Attention can be enabled for GPU runs (see LitGPT docs)
""")
