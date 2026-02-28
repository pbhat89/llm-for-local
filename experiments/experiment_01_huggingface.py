"""
experiment_01_huggingface.py
----------------------------
Framework : Hugging Face Transformers
Models    : Phi-2 (2.7B), Qwen2-1.5B, TinyLlama-1.1B

What this explores
------------------
The most straightforward way to run an SLM in Python.
AutoModelForCausalLM loads full-precision (FP32) weights from a
local folder. Fast to prototype with, but noticeably slower on CPU
than GGUF-based runtimes (see experiments 02 and 03).

Run
---
    python experiments/experiment_01_huggingface.py

Prerequisites
-------------
    pip install transformers huggingface_hub
    Models are downloaded automatically on first run (several GB each).
    Set HF_HOME env-var to control where they are cached.
"""

import time
from pathlib import Path

from huggingface_hub import snapshot_download
from transformers import AutoModelForCausalLM, AutoTokenizer

from shared_utils import section, timed_generate

# ── 1. Model registry ─────────────────────────────────────────────────────────
# Maps HuggingFace repo-id to a local cache sub-folder.
BASE = Path("./models/hf")

MODELS = {
    "microsoft/phi-2":                     BASE / "phi-2",
    "Qwen/Qwen2-1.5B-Instruct":            BASE / "qwen2-1.5b",
    "TinyLlama/TinyLlama-1.1B-Chat-v1.0": BASE / "tinyllama",
}


def download_models():
    """
    Pull each model once from the Hub into a local folder.
    snapshot_download is idempotent — safe to call repeatedly.
    """
    for repo_id, save_path in MODELS.items():
        print(f"Downloading {repo_id} to {save_path} ...")
        snapshot_download(repo_id=repo_id, local_dir=str(save_path))
        print(f"  done\n")


def generate_text(
    model_path,
    prompt: str,
    max_new_tokens: int = 80,
    temperature: float = 0.7,
    do_sample: bool = True,
) -> str:
    """
    Load tokenizer + model from model_path, run inference, return decoded text.
    Note: model is reloaded each call — acceptable for experiments, not for apps.
    """
    tokenizer = AutoTokenizer.from_pretrained(str(model_path), trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(str(model_path), trust_remote_code=True)
    inputs = tokenizer(prompt, return_tensors="pt")
    output = model.generate(
        inputs["input_ids"],
        max_new_tokens=max_new_tokens,
        do_sample=do_sample,
        temperature=temperature,
    )
    return tokenizer.decode(output[0], skip_special_tokens=True)


if __name__ == "__main__":
    # Uncomment to download models on first run:
    # download_models()

    PROMPT = "Q: Which city is the Eiffel Tower located in?\nA:"
    results = {}

    for repo_id, local_path in MODELS.items():
        section(f"HuggingFace - {repo_id}")
        label = repo_id.split("/")[-1]
        text, elapsed = timed_generate(label, generate_text, local_path, PROMPT)
        results[label] = elapsed

    section("Inference Time Summary (HuggingFace / CPU)")
    for name, t in results.items():
        print(f"  {name:<35} {t:>7.2f}s")

    print("""
Observations (from the article):
  - TinyLlama was fastest  (~9 s)
  - Phi-2 and Qwen2 each ~12 s
  - Answers correct but verbose -- SLMs carry extra training context
  - HF Transformers is heavy on startup; not speed-optimised for CPU
""")
