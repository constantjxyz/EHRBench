import pandas as pd
import polars as pl

SEMMED_COLS = ["SUBJECT_CUI", "SUBJECT_NAME", "PREDICATE", "OBJECT_CUI", "OBJECT_NAME", "SENTENCE_ID"]

CAUSE_REL = {"CAUSES", "PRODUCES", "CONVERTS_TO", }
AFFECT_REL = {"PREDISPOSES", "COMPLICATES", "STIMULATES", "AUGMENTS", "AFFECTS"}
ASSOC_REL = {"ASSOCIATED_WITH", "COEXISTS_WITH", "INTERACTS_WITH"}
USAGE_REL = {"TREATS", "DIAGNOSES", "ADMINISTERED_TO", "USED_FOR", "MEASUREMENT_OF", "METHOD_OF", "PREVENTS", "INHIBITS", "DISRUPTS",}
ONTO_REL = {"ISA", "PART_OF", "PROCESS_OF", "LOCATION_OF", "OCCURS_IN", "MANIFESTATION_OF"}
NEG_CAUSE_REL = {"NEG_CAUSES","PRODUCES", "CONVERTS_TO",  }
NEG_AFFECT_REL = {"NEG_PREDISPOSES", "NEG_COMPLICATES", "NEG_STIMULATES", "NEG_AUGMENTS", "NEG)AFFECTS"}
NEG_ASSOC_REL = {"NEG_ASSOCIATED_WITH", "NEG_COEXISTS_WITH", "NEG_INTERACTS_WITH"}
NEG_USAGE_REL = {"NEG_TREATS", "NEG_DIAGNOSES", "NEG_ADMINISTERED_TO", "NEG_USED_FOR", "NEG_MEASUREMENT_OF", "NEG_METHOD_OF", "NEG_PREVENTS", "NEG_INHIBITS", "NEG_DISRUPTS",}
VALID_REL = CAUSE_REL |AFFECT_REL| ASSOC_REL | USAGE_REL | ONTO_REL
REL_SETS = {
    "cause": CAUSE_REL,
    "affect": AFFECT_REL,
    "assoc": ASSOC_REL,
    "usage": USAGE_REL,
    "neg_cause": NEG_CAUSE_REL,
    "neg_affect": NEG_AFFECT_REL,
    "neg_assoc": NEG_ASSOC_REL,
    "neg_usage": NEG_USAGE_REL,
}

def load_semmed_relation(path):
    """Load SemMedDB Relation CSV."""
    print("LOADING SEMMED RELATION")
    df = pd.read_csv(path, encoding="latin1", dtype=str, on_bad_lines="skip")
    return df

def load_semmed_sentence(path):
    '''Load SemmedDB Sentence CSV'''
    print("LOADING SEMMED SENTENCE")
    df = pd.read_csv(path, encoding="latin1", dtype=str, on_bad_lines="skip")
    return df

def load_semmed_relation_pl(path: str) -> pl.DataFrame:
    print("LOADING SEMMED RELATION (polars)...")
    df = pl.read_csv(
        path,
        has_header=True,
        dtypes={c: pl.Utf8 for c in SEMMED_COLS},
        ignore_errors=True,
        infer_schema_length=0,
    )

    # normalize predicate once (upper + remove ')')
    # use literal replacement to avoid regex error on ')'
    pred = pl.col("PREDICATE").cast(pl.Utf8).str.to_uppercase()

    # prefer replace_all(literal=True) if supported; fallback to replace(literal=True)
    try:
        df = df.with_columns(
            pred.str.replace_all(")", "", literal=True).alias("PRED_CLEAN")
        )
    except TypeError:
        df = df.with_columns(
            pred.str.replace(")", "", literal=True).alias("PRED_CLEAN")
        )

    return df



def load_semmed_sentence_pl(path: str) -> pl.DataFrame:
    print("LOADING SEMMED SENTENCE (polars)...")
    df = pl.read_csv(
        path,
        has_header=True,
        ignore_errors=True,
        infer_schema_length=0,
    )
    # only keep useful cols if present
    cols = [c for c in ["SENTENCE_ID", "SENTENCE"] if c in df.columns]
    return df.select(cols) if cols else df