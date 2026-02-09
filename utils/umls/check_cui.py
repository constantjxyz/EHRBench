import requests


def get_local_cui(term, df_mrconso):
    """Exact-string CUI lookup in MRCONSO."""
    rows = df_mrconso[df_mrconso["STR"] == term]
    return rows["CUI"].iloc[0] if not rows.empty else None


def query_umls_api_cui(term, api_key):
    """Fallback CUI lookup via UMLS REST API."""
    # print(term)
    url = "https://uts-ws.nlm.nih.gov/rest/search/current"
    params = {"string": term, "apiKey": api_key, "pageNumber": 1, "partialSearch": True}
    try:
        r = requests.get(url, params=params, timeout=5)
        r.raise_for_status()
        results = r.json().get("result", {}).get("results", [])
        return results[0].get("ui") if results else None
    except Exception as e:
        print(f"UMLS API error for '{term}': {e}")
        return None

def query_umls_api_cui_drugbank(term: str, api_key: str) -> str | None:
    """CUI lookup via UMLS REST API, restricted to DrugBank (SAB=DRUGBANK)."""
    term = (term or "").strip()
    if not term:
        return None

    url = "https://uts-ws.nlm.nih.gov/rest/search/current"
    params = {
        "string": term,
        "apiKey": api_key,
        "sabs": "DRUGBANK",        # limit source to DrugBank
        "partialSearch": "true",   # keep your previous behavior
        # "searchType": "words",   # default is words; you can set "exact" if needed
    }
    try:
        r = requests.get(url, params=params, timeout=10)
        r.raise_for_status()
        results = r.json().get("result", {}).get("results", [])
        return results[0].get("ui") if results else None
    except Exception as e:
        print(f"UMLS API (DrugBank) error for '{term}': {e}")
        return None


def check_cui(term, df_mrconso, api_key):
    """Local MRCONSO lookup with API fallback."""
    return get_local_cui(term, df_mrconso) or query_umls_api_cui(term, api_key)

def check_cui_drugbank(term, df_mrconso, api_key):
    """Local MRCONSO lookup with API fallback."""
    return get_local_cui(term, df_mrconso) or query_umls_api_cui_drugbank(term, api_key)