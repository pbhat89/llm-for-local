"""
shared_utils.py
---------------
Tiny helpers reused across all experiment scripts.
Nothing fancy — just timing and pretty-printing so each
experiment file stays focused on the framework it explores.
"""

import time


def timed_generate(label: str, fn, *args, **kwargs):
    """
    Run fn(*args, **kwargs), print the result and elapsed time.
    Returns (generated_text, elapsed_seconds).
    """
    t0 = time.time()
    result = fn(*args, **kwargs)
    elapsed = time.time() - t0
    print(f"[{label}]")
    print(result)
    print(f"  timing: {elapsed:.2f}s\n")
    return result, elapsed


def section(title: str):
    """Print a visible section divider."""
    width = 60
    print("\n" + "=" * width)
    print(f"  {title}")
    print("=" * width)
