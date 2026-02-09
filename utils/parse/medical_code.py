import re

# Patterns that are allowed as non-codes (e.g., COVID-19, cytokines)
_NON_CODE_ALLOW_PATTERNS = [
    re.compile(r"^covid[- ]?19$", re.I),
    re.compile(r"^h1n1$", re.I),
    re.compile(r"^(il|tgf|tnf)[- ]?\d+[a-z]?$", re.I),  # IL-6, TNF-alpha, TGF-beta (incl. β)
    re.compile(r"^tnf[- ]?(alpha|β|beta)$", re.I),
    re.compile(r"^p\d+$", re.I),                         # e.g., p53
]

_CODE_PATTERNS = [
    # UMLS CUI
    re.compile(r"^C\d{7}$"),

    # ICD-10-CM: I10, E11.9, A41.9, etc.
    re.compile(r"^[A-TV-Z][0-9][0-9A-Z](?:\.[0-9A-Z]{1,4})?$", re.I),

    # ICD-9-CM diagnosis: 401.9, 250.00
    re.compile(r"^\d{3}(?:\.\d{1,2})?$"),

    # ICD-9 V/E codes: V45.89, E878.2
    re.compile(r"^[VE]\d{2,3}(?:\.\d{1,2})?$", re.I),

    # LOINC: 4548-4
    re.compile(r"^\d{1,5}-\d$"),

    # CPT (5 digits) / HCPCS (1 letter + 4 digits)
    re.compile(r"^\d{5}$"),
    re.compile(r"^[A-Z]\d{4}$", re.I),

    # ATC: A10BA02
    re.compile(r"^[A-Z]\d{2}[A-Z]{2}\d{2}$", re.I),

    # NDC: 12345-6789-01 / 1234-5678-90
    re.compile(r"^\d{4,5}-\d{3,4}-\d{1,2}$"),
]

_CODE_PREFIXES = ("icd", "icd9", "icd10", "snomed", "cpt", "loinc", "rxnorm", "ndc", "umls", "hcpcs")

def _is_allowed_non_code(s: str) -> bool:
    ss = s.strip()
    return any(p.match(ss) for p in _NON_CODE_ALLOW_PATTERNS)

def looks_like_medical_code(s: str) -> bool:
    if not isinstance(s, str):
        return True
    ss = s.strip()
    if ss == "":
        return True
    if _is_allowed_non_code(ss):
        return False

    low = ss.lower()

    if any(low.startswith(p + ":") or low.startswith(p + " ") for p in _CODE_PREFIXES):
        return True

    if any(p.match(ss) for p in _CODE_PATTERNS):
        return True

    if ss.isdigit():
        if len(ss) >= 6:
            return True
        return False

    if (" " not in ss) and any(ch.isdigit() for ch in ss) and len(ss) <= 12:
        return True

    return False

def is_entity_name(s: str) -> bool:
    if not isinstance(s, str):
        return False
    ss = s.strip()
    if ss == "":
        return False
    if not any(ch.isalpha() for ch in ss):
        return False
    if looks_like_medical_code(ss):
        return False
    return True
