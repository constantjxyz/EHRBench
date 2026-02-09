import pandas as pd
import polars as pl

MRCONSO_COLS = [
    "CUI", "LAT", "TS", "LUI", "STT", "SUI", "ISPREF", "AUI", "SAUI",
    "SCUI", "SDUI", "SAB", "TTY", "CODE", "STR", "SRL", "SUPPRESS", "CVF",
]

MRDEF_COLS = ["CUI", "AUI", "ATUI", "SATUI", "SAB", "DEF",]

import re


def load_mrconso(path):
    """Load MRCONSO.RRF into a DataFrame."""
    print("LOADING MRCONSO")
    df = pd.read_csv(path, sep="|", header=None, dtype=str, low_memory=False).iloc[:, :18]
    df.columns = MRCONSO_COLS
    print(df[df['SAB'] == 'MDR']['LAT'].value_counts())
    return df

def load_mrdef(path):
    "Load MRDEF.RRF into a Dataframe"
    print("LOADING MRDEF")  
    df = pd.read_csv(path, sep="|", header=None, dtype=str, low_memory=False, usecols=range(6))
    df.columns = MRDEF_COLS
    # mask non-english definition
    sab = df['SAB'].astype(str)
    mask_non_eng = (
        (sab.str.startswith('MSH') & (sab != 'MSH')) |
        (sab.str.startswith('MDR') & (sab != 'MDR')) |
        (sab == 'SCTSPA')
    )
    df_def_eng_like = df[~mask_non_eng]
    return df_def_eng_like

def load_mrconso_pl(path: str) -> pl.DataFrame:
    """
    Robust MRCONSO.RRF loader for Polars.
    Key: disable quote parsing (quote_char=None) because RRF is not strict CSV.
    """
    print("LOADING MRCONSO (polars)...")

    # MRCONSO lines often end with a trailing '|', so add a dummy col then drop it
    cols = MRCONSO_COLS + ["_DUMMY"]

    df = pl.read_csv(
        path,
        separator="|",
        has_header=False,
        new_columns=cols,
        schema_overrides={c: pl.Utf8 for c in cols},
        quote_char=None,                 # ✅ treat " as normal character
        truncate_ragged_lines=True,      # ✅ tolerate malformed line lengths
        ignore_errors=False,             # ✅ do NOT silently drop rows
        infer_schema_length=0,
    ).drop("_DUMMY")

    # keep only needed cols for speed/memory
    return df.select(["STR", "CUI", "SAB"])


def load_mrdef_pl(path: str) -> pl.DataFrame:
    """
    Robust MRDEF.RRF loader for Polars.
    """
    print("LOADING MRDEF (polars)...")

    cols = MRDEF_COLS + ["_DUMMY"]
    df = pl.read_csv(
        path,
        separator="|",
        has_header=False,
        new_columns=cols,
        schema_overrides={c: pl.Utf8 for c in cols},
        quote_char=None,                 # ✅ same fix
        truncate_ragged_lines=True,
        ignore_errors=False,
        infer_schema_length=0,
    ).drop("_DUMMY")

    # mask non-english definition (match your pandas logic)
    sab = pl.col("SAB").cast(pl.Utf8)
    mask_non_eng = (
        (sab.str.starts_with("MSH") & (sab != pl.lit("MSH"))) |
        (sab.str.starts_with("MDR") & (sab != pl.lit("MDR"))) |
        (sab == pl.lit("SCTSPA"))
    )
    df = df.filter(~mask_non_eng)

    return df.select(["CUI", "DEF"])
    