import re
import json
from typing import Optional, List

def extract_json_block(text: str, block_idx: int = 0, max_blocks: int = 5) -> str:
    """
    Return the `block_idx`-th JSON-looking substring from LLM output as a raw string.

    - First, search inside fenced code blocks: ```json ... ``` or ``` ... ```
    - If none found, fall back to balanced JSON object/array in the whole text.
    """
    candidates: List[str] = []

    fence_pat = re.compile(r"```(?:json)?\s*([\s\S]*?)\s*```", re.IGNORECASE)
    for m in fence_pat.finditer(text):
        if len(candidates) >= max_blocks:
            break
        inner = (m.group(1) or "").strip()
        if not inner:
            continue

    # Inside fenced blocks, extract all JSON objects/arrays (may contain multiple)
        remain = max_blocks - len(candidates)
        js = _extract_all_json_substrings(inner, limit=remain)
        candidates.extend(js)

    # Fallback: whole text
    if not candidates:
        js = _extract_all_json_substrings(text, limit=1)
        if not js:
            raise ValueError("No JSON object/array found in LLM output.")
        candidates = js

    if block_idx < 0 or block_idx >= len(candidates):
        raise IndexError(f"Requested JSON block {block_idx}, but only found {len(candidates)} block(s).")

    return candidates[block_idx].strip()


def _extract_all_json_substrings(s: str, limit: int = 5) -> List[str]:
    """
    Extract multiple balanced JSON object/array substrings from s.
    Tries every '{' / '[' position; returns up to `limit` substrings.
    """
    out: List[str] = []
    seen = set()

    for start in range(len(s)):
        if s[start] not in "{[":
            continue
        sub = _extract_balanced_from(s, start)
        if sub is None:
            continue
        if sub in seen:
            continue
        seen.add(sub)
        out.append(sub)
        if len(out) >= limit:
            break

    return out


def _extract_balanced_from(s: str, start: int) -> Optional[str]:
    """
    Extract balanced JSON object/array substring starting exactly at `start` (s[start] must be '{' or '[').
    Lightweight bracket balancer with string/escape awareness.
    """
    open_ch = s[start]
    if open_ch not in "{[":
        return None
    close_ch = "}" if open_ch == "{" else "]"

    depth = 0
    in_str = False
    escape = False

    for i in range(start, len(s)):
        ch = s[i]

        if in_str:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_str = False
            continue

        if ch == '"':
            in_str = True
            continue

        if ch == open_ch:
            depth += 1
        elif ch == close_ch:
            depth -= 1
            if depth == 0:
                return s[start:i + 1]

    return None


def parse_json_with_key(raw_text: str, key: Optional[str], max_tries: int = 5):
    if not raw_text or not isinstance(raw_text, str):
        return None

    for i in range(max_tries):
        try:
            parsed = extract_json_block(raw_text, block_idx=i, max_blocks=max_tries)
            if isinstance(parsed, str):
                parsed = json.loads(parsed)

            if isinstance(parsed, dict):
                if key is None:
                    return parsed
                if key in parsed:
                    return parsed[key]

            if isinstance(parsed, list) and key is None:
                return parsed

        except Exception:
            continue

    return None
