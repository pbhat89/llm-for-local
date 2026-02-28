"""
experiment_05_benchmark.py
--------------------------
Cross-framework benchmark: compares inference times side-by-side.

This script does NOT require all frameworks to be installed.
It tries each one, skips gracefully if missing, and prints a table.

Run
---
    python experiments/experiment_05_benchmark.py
    # Redirect to file:
    python experiments/experiment_05_benchmark.py | tee ../notes_benchmark.txt
"""

import time
from shared_utils import section

PROMPT = "Q: Which city is the Eiffel Tower located in?\nA:"
MAX_TOKENS = 64
results = []


def try_hf(model_path: str, label: str):
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(model_path, trust_remote_code=True)
        inputs = tokenizer(PROMPT, return_tensors="pt")
        t0 = time.time()
        out = model.generate(inputs["input_ids"], max_new_tokens=MAX_TOKENS)
        elapsed = time.time() - t0
        text = tokenizer.decode(out[0], skip_special_tokens=True)
        results.append({"framework": "HuggingFace", "model": label,
                         "time_s": round(elapsed, 2), "output": text[:80]})
    except Exception as e:
        print(f"  HF / {label} skipped: {e}")


def try_llamacpp(gguf_path: str, label: str, n_ctx: int = 2048):
    try:
        from llama_cpp import Llama
        llm = Llama(model_path=gguf_path, n_ctx=n_ctx, verbose=False)
        t0 = time.time()
        out = llm(PROMPT, max_tokens=MAX_TOKENS)
        elapsed = time.time() - t0
        text = out["choices"][0]["text"].strip()
        results.append({"framework": "llama.cpp", "model": label,
                         "time_s": round(elapsed, 2), "output": text[:80]})
    except Exception as e:
        print(f"  llama.cpp / {label} skipped: {e}")


def try_ollama(model_name: str, label: str):
    try:
        import ollama
        t0 = time.time()
        resp = ollama.chat(model=model_name,
                           messages=[{"role": "user", "content": PROMPT}])
        elapsed = time.time() - t0
        text = resp["message"]["content"]
        results.append({"framework": "Ollama", "model": label,
                         "time_s": round(elapsed, 2), "output": text[:80]})
    except Exception as e:
        print(f"  Ollama / {label} skipped: {e}")


# ── Edit paths below to match your setup ─────────────────────────────────────
if __name__ == "__main__":
    section("Running cross-framework benchmark ...")

    try_hf("./models/hf/tinyllama",              "tinyllama")
    try_llamacpp("./models/gguf/tinyllama-q4.gguf", "tinyllama")
    try_llamacpp("./models/gguf/phi-2-q4.gguf",     "phi-2")
    try_ollama("tinyllama",                          "tinyllama")

    section("Results (sorted by time)")
    print(f"  {'Framework':<14} {'Model':<20} {'Time (s)':>8}  Output snippet")
    print("  " + "-" * 72)
    for r in sorted(results, key=lambda x: x["time_s"]):
        print(f"  {r['framework']:<14} {r['model']:<20} {r['time_s']:>8.2f}  {r['output']}")
