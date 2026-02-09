import re
import html
from typing import Optional

_TAG_RE = re.compile(r"<[^>]+>")

def clean_text(s: str, strip_html: bool = True) -> str:
    """Clean text: strip HTML tags (optional), unescape entities, and normalize whitespace."""
    if s is None:
        return ""
    if strip_html:
        s = _TAG_RE.sub(" ", s)  # remove HTML tags
    s = html.unescape(s)  # e.g., &nbsp;
    s = re.sub(r"\s+", " ", s).strip()  # normalize whitespace
    return s

def truncate_text(
    s: str,
    max_chars: int = 400,
    max_words: Optional[int] = None,
    max_tokens_approx: Optional[int] = None,
    ellipsis: str = "..."
) -> str:
    """Truncate text.

    Priority: max_tokens_approx > max_words > max_chars.
    token_approx is a whitespace token count.
    """
    if not s:
        return s
    if max_tokens_approx is not None:
        toks = s.split()
        if len(toks) > max_tokens_approx:
            return " ".join(toks[:max_tokens_approx]).rstrip() + ellipsis
        return s
    if max_words is not None:
        words = s.split()
        if len(words) > max_words:
            return " ".join(words[:max_words]).rstrip() + ellipsis
        return s
    if max_chars is not None and len(s) > max_chars:
        return s[:max_chars].rstrip() + ellipsis
    return s

_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")

def truncate_by_sentences(text: str, max_sentences: int = 2, ellipsis: str = " ...") -> str:
    text = text.strip()
    if not text:
        return text
    sents = _SENT_SPLIT_RE.split(text)
    if len(sents) <= max_sentences:
        return text
    out = " ".join(sents[:max_sentences]).strip()
    return out + ellipsis

def get_local_definition(
    cui,
    df_mrdef,
    *,
    strip_html: bool = True,
    max_sentences: Optional[int] = 2,
) -> Optional[str]:
    rows = df_mrdef[df_mrdef["CUI"] == cui]
    if rows.empty:
        return None
    d = rows["DEF"].iloc[0]
    if d is None:
        return None
    d = clean_text(str(d), strip_html=strip_html)
    if max_sentences is not None:
        d = truncate_by_sentences(d, max_sentences=max_sentences)
    return d

def check_definition(cui, df_mrdef):
    return get_local_definition(cui, df_mrdef, max_sentences=4)
