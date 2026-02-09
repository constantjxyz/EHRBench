from typing import Dict, List, Any


def new_usage() -> dict:
    return {
        "n_calls": 0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,
        "elapsed_sec": 0.0,
        "cost": 0.0,
    }

def merge_usage(dst: dict, src: dict | None, *, elapsed_sec: float | None = None):
    """
    Merge `src` usage into `dst` by summation.

    - If src is None -> no-op (except elapsed_sec if provided).
    - If src lacks n_calls (HF case), count it as 1 call.
    - elapsed_sec can be passed separately (recommended) or be included in src.
    """
    if not src:
        if elapsed_sec is not None:
            dst["elapsed_sec"] += float(elapsed_sec)
        return

    # n_calls: Azure/OpenAI usually provides it, HF doesn't -> default 1 per call
    dst["n_calls"] += int(src.get("n_calls", 1))
    dst["prompt_tokens"] += int(src.get("prompt_tokens", 0))
    dst["completion_tokens"] += int(src.get("completion_tokens", 0))
    dst["total_tokens"] += int(src.get("total_tokens", 0))
    dst["cost"] += float(src.get("cost", 0.0))

    # elapsed: prefer explicit arg, fallback to src["elapsed_sec"]
    if elapsed_sec is None:
        elapsed_sec = src.get("elapsed_sec", None)
    if elapsed_sec is not None:
        dst["elapsed_sec"] += float(elapsed_sec)

def _merge_usage_sum(usage_total: Dict[str, Any], usage_new: Dict[str, Any]) -> Dict[str, Any]:
    """Sum numeric top-level usage fields across attempts."""
    if not isinstance(usage_total, dict):
        usage_total = {}
    if not isinstance(usage_new, dict):
        return usage_total
    out = dict(usage_total)
    for k, v in usage_new.items():
        if isinstance(v, (int, float)):
            out[k] = (out.get(k, 0) or 0) + v
        # if nested dict, you can extend this later; keep minimal now
    return out
