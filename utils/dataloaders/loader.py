import os
import json
import pandas as pd
import numpy as np
from tqdm import tqdm
from typing import Optional, Any, Dict, List
import re
from datetime import datetime
from collections import defaultdict

def parse_json(s):
    '''parse a column of string in dataframe to be json'''
    if pd.isna(s) or not s or str(s).lower() == "none":
            return {}
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        return {}

def parse_mixed_timestamp(ts):
    if pd.isna(ts) or ts == "" or str(ts).lower() == "none":
        return None
    ts = str(ts).strip()

    # pandas first
    dt = pd.to_datetime(ts, errors="coerce")
    if not pd.isna(dt):
        return dt.to_pydatetime()

    # fallback old manual formats (保留旧功能)
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M", "%Y-%m-%d"):
        try:
            return datetime.strptime(ts, fmt)
        except ValueError:
            continue
    return None


def load_metadata_dataframe(file_path):
    """
    Load the metadata CSV into a structured pandas DataFrame.
    - Converts `timestamp` to datetime or date automatically.
    - Parses `attributes_json` from string to Python dict.
    - Ensures consistent column types.
    """
    # --- Step 1: Load CSV ---
    df = pd.read_csv(file_path, dtype={"patient_id": str, "event_type": str, "timestamp": str, "attributes_json": str})
    df["timestamp"] = df["timestamp"].apply(parse_mixed_timestamp)

    # --- Step 3: Parse attributes_json ---
    df["attributes_json"] = df["attributes_json"].apply(parse_json)
    # --- Step 4: Sort for readability ---
    df = df.sort_values(by=["patient_id", "timestamp"], ascending=[True, True]).reset_index(drop=True)
    print(f"[Info] Loaded metadata for {df['patient_id'].nunique()} patients, total events: {len(df)}.")
    return df

def load_event_parquets(load_dir: str) -> pd.DataFrame:
    """
    Load and merge all event parquet chunks in sorted order (event_chunk_000.parquet, etc.)
    into a single DataFrame.
    Args:
        load_dir (str): Directory containing event_chunk_*.parquet files.
    Returns:
        pd.DataFrame: Merged DataFrame containing all events.
    """
    # List all parquet files matching pattern
    all_files = [
        f for f in os.listdir(load_dir)
        if re.match(r"event_chunk_\d{5}\.parquet$", f)
    ]
    if not all_files:
        raise FileNotFoundError(f"No event_chunk_*.parquet files found in '{load_dir}'")
    # Sort files by numeric order (e.g., 00001, 00002, ...)
    all_files.sort(key=lambda x: int(re.search(r"(\d{5})", x).group(1)))
    print(f"[Info] Found {len(all_files)} parquet files in '{load_dir}'.")
    dataframes = []
    for filename in tqdm(all_files, desc="Loading parquet chunks", unit="file"):
        file_path = os.path.join(load_dir, filename)
        df = pd.read_parquet(file_path)
        # df["attributes_json"] = df["attributes_json"].apply(parse_json)
        dataframes.append(df)
    merged_df = pd.concat(dataframes, ignore_index=True)
    print(f"[Done] Merged {len(all_files)} chunks into one DataFrame with {len(merged_df)} total rows.")
    return merged_df


class EHRLoader:
    """
    Clean EHR loader:
    - Visit events split into: general / diagnosis / treatment(=treatment+procedure)
    - transform_sample_text supports task_mode:
        - diagnosis: single visit -> general + diagnosis
        - treatment: single visit -> general + diagnosis + treatment
        - prognosis: pair -> prior(all) + next(general + diagnosis)
    """

    # =========================
    # Init / Loading
    # =========================
    def __init__(self, metadata_path: str, event_dir: str):
        self.meta = load_metadata_dataframe(metadata_path)
        self.events = load_event_parquets(event_dir)
        self._normalize_schema()
        self._build_visit_event_cache()

        self.patient_ids = self.meta["patient_id"].unique()

        self.samples: Dict[str, Dict[str, Any]] = {}
        self.sample_ids: Optional[np.ndarray] = None
        self.sample_list: List[Dict[str, Any]] = []

    # =========================
    # Utils: normalization + JSON
    # =========================
    @staticmethod
    def _normalize_visit_id(x) -> Optional[str]:
        if pd.isna(x) or x is None or str(x).strip().lower() in ("", "none", "nan"):
            return None
        s = str(x).strip()
        try:
            return str(int(float(s)))
        except Exception:
            return s

    def _normalize_schema(self):
        if "visit_id" in self.meta.columns:
            self.meta["visit_id"] = self.meta["visit_id"].apply(self._normalize_visit_id)
        if "visit_id" in self.events.columns:
            self.events["visit_id"] = self.events["visit_id"].apply(self._normalize_visit_id)

        if "attributes_json" in self.meta.columns:
            self.meta["attributes_json"] = self.meta["attributes_json"].apply(
                lambda x: x if isinstance(x, dict) else parse_json(x)
            )
        if "attributes_json" in self.events.columns:
            self.events["attributes_json"] = self.events["attributes_json"].apply(
                lambda x: x if isinstance(x, dict) else parse_json(x)
            )

    @staticmethod
    def _jsonable(x: Any) -> Any:
        """Make dict/list datetime-safe for json.dumps."""
        if isinstance(x, dict):
            return {k: EHRLoader._jsonable(v) for k, v in x.items()}
        if isinstance(x, list):
            return [EHRLoader._jsonable(v) for v in x]
        # pandas Timestamp / datetime / NaT
        if x is pd.NaT:
            return None
        if hasattr(x, "isoformat"):
            try:
                return x.isoformat(sep=" ")
            except TypeError:
                return x.isoformat()
        return x

    def _dump_json(self, obj: Any, compact_json=False) -> str:
        """Dump JSON in compact or pretty format controlled by self.compact_json."""
        obj = self._jsonable(obj)
        if compact_json:
            return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))
        else:
            return json.dumps(obj, ensure_ascii=False, indent=2)

    def _build_visit_event_cache(self):
        """cache build: (patient_id, visit_id) -> [event_dict, ...] Avoids df.apply(axis=1) and groupby.apply(list)."""
        cache = defaultdict(list)
        # Faster than iterrows()/apply(): iterate via itertuples
        for row in self.events.itertuples(index=False):
            attrs = row.attributes_json if isinstance(row.attributes_json, dict) else {}
            ev = dict(attrs)  # copy
            ev["event_type"] = row.event_type
            ev["timestamp"] = row.timestamp
            cache[(row.patient_id, row.visit_id)].append(ev)
        self._visit_events = dict(cache)

    def _get_visit_events(self, patient_id: str, visit_id: str) -> List[Dict[str, Any]]:
        return self._visit_events.get((patient_id, visit_id), [])

    # =========================
    # NEW: event split into 3 classes
    # =========================
    @staticmethod
    def _split_visit_events(events: List[Dict[str, Any]]) -> Dict[str, List[Dict[str, Any]]]:
        """
        Split events into:
          - general: everything else
          - diagnosis: event_type == 'diagnosis'
          - treatment: event_type in {'treatment', 'procedure', 'prescription'}
        """
        out = {"general": [], "diagnosis": [], "treatment": []}
        for ev in events or []:
            et = (ev.get("event_type") or "").lower().strip()
            if et == "diagnosis":
                out["diagnosis"].append(ev)
            elif et in ("treatment", "procedure", "prescription"):
                out["treatment"].append(ev)
            else:
                out["general"].append(ev)
        # Backward-compat alias
        out["prescription"] = out["treatment"]
        return out

    # =========================
    # Visit record builder (shared)
    # =========================
    def _build_visit_record_from_meta_row(self, row: pd.Series) -> Optional[Dict[str, Any]]:
        pid = row["patient_id"]
        vid = row.get("visit_id")
        if vid is None:
            return None
        vid = str(vid)

        attrs = row["attributes_json"] if isinstance(row["attributes_json"], dict) else {}
        visit_attrs = dict(attrs)
        visit_attrs["visit_id"] = vid
        visit_attrs["timestamp"] = row.get("timestamp")

        events_raw = self._get_visit_events(pid, vid)
        events_split = self._split_visit_events(events_raw)

        return {
            "visit_id": vid,
            "timestamp": row.get("timestamp"),
            "visit_attrs": visit_attrs,      # <-- general info (age/outcome/etc.) lives here
            "events_raw": events_raw,        # optional: keep for debugging
            "events": events_split,          # general/diagnosis/treatment
        }

    # =========================
    # Sample builders
    # =========================
    def build_samples(self, mode: str = "single", only_multi_visit_patients: bool = False) -> List[Dict[str, Any]]:
        """
        mode:
          - single: each visit is a sample
          - pair: prior visit -> next visit (used for prognosis task_mode)
        """
        if mode not in ("single", "pair"):
            raise ValueError("mode must be one of: 'single' or 'pair'")

        visit_rows = self.meta[self.meta["event_type"] == "visit"].copy()

        if only_multi_visit_patients:
            vc = visit_rows.groupby("patient_id")["visit_id"].nunique()
            keep_pids = set(vc[vc > 1].index.tolist())
            visit_rows = visit_rows[visit_rows["patient_id"].isin(keep_pids)]

        visit_rows = visit_rows.sort_values(by=["patient_id", "timestamp", "visit_id"], ascending=[True, True, True])

        samples: Dict[str, Dict[str, Any]] = {}

        if mode == "single":
            for _, row in visit_rows.iterrows():
                pid = row["patient_id"]
                vid = row.get("visit_id")
                if vid is None:
                    continue
                visit_record = self._build_visit_record_from_meta_row(row)
                if visit_record is None:
                    continue

                sid = f"{pid}_v{vid}"
                samples[sid] = {
                    "sample_id": sid,
                    "mode": "single",
                    "patient_id": pid,
                    "visit_id": str(vid),
                    "visit_record": visit_record,
                }

        else:  # pair
            for pid, g in visit_rows.groupby("patient_id", sort=False):
                g = g.sort_values(by=["timestamp", "visit_id"], ascending=[True, True])
                if len(g) <= 1:
                    continue

                for i in range(len(g) - 1):
                    prior_row = g.iloc[i]
                    next_row = g.iloc[i + 1]

                    prior_visit = self._build_visit_record_from_meta_row(prior_row)
                    next_visit = self._build_visit_record_from_meta_row(next_row)
                    if prior_visit is None or next_visit is None:
                        continue

                    sid = f"{pid}_v{prior_visit['visit_id']}_to_v{next_visit['visit_id']}"
                    samples[sid] = {
                        "sample_id": sid,
                        "mode": "pair",
                        "patient_id": pid,
                        "prior_visit": prior_visit,  # all info
                        "next_visit": next_visit,  # keep full visit info; transform later
                    }

        self.samples = samples
        self.sample_ids = np.array(list(samples.keys()), dtype=str)
        self.sample_list = [samples[sid] for sid in self.sample_ids]
        print(f"Built {len(self.sample_list)} samples (mode={mode}).")
        return self.sample_list

    # =========================
    # Transform text in 3 TASK MODES
    # =========================
    def transform_sample_text(self, sample_id: str, task_mode: str, compact_json=True) -> str:
        """
        task_mode:
          - diagnosis: single visit -> general + diagnosis
          - treatment: single visit -> general + diagnosis + treatment
          - prognosis: pair -> prior(all) + next(general + diagnosis)
        """
        if task_mode not in ("diagnosis", "treatment", "prognosis"):
            raise ValueError("task_mode must be one of: diagnosis, treatment, prognosis")

        s = self.samples[sample_id]
        lines = []
        lines.append(f"SAMPLE_ID:{s['sample_id']}")
        lines.append(f"TASK_MODE:{task_mode}")
        lines.append(f"PATIENT_ID:{s['patient_id']}")
        lines.append("")

        if task_mode in ("diagnosis", "treatment"):
            if s["mode"] != "single":
                raise ValueError(f"task_mode={task_mode} requires a single-visit sample, got mode={s['mode']}")

            vr = s["visit_record"]
            general = {
                "visit_attrs": vr["visit_attrs"],
                "general_events": vr["events"]["general"],
            }
            diagnosis = vr["events"]["diagnosis"]
            treatment = vr["events"].get("treatment") or vr["events"].get("prescription") or []

            if task_mode == "diagnosis":
                payload = {
                    "general": general,
                    "diagnosis": diagnosis,
                }
            else:  # treatment
                payload = {
                    "general": general,
                    "diagnosis": diagnosis,
                    "treatment": treatment,
                }

            lines.append("VISIT_INPUT:")
            lines.append(self._dump_json(payload, compact_json=compact_json))
            # lines.append(self._pretty(payload))
            # lines.append(payload)
            lines.append("")
            return "\n".join(lines)

        # prognosis (pair)
        if s["mode"] != "pair":
            raise ValueError(f"task_mode=prognosis requires a pair sample, got mode={s['mode']}")

        prior = s["prior_visit"]
        nxt = s["next_visit"]

        # prior: ALL info (general + diagnosis + treatment)
        prior_payload = {
            "general": {"visit_attrs": prior["visit_attrs"], "general_events": prior["events"]["general"]},
            "diagnosis": prior["events"]["diagnosis"],
            "treatment": prior["events"].get("treatment") or prior["events"].get("prescription") or [],
        }

        # next: ONLY general + diagnosis
        next_payload = {
            "general": {"visit_attrs": nxt["visit_attrs"], "general_events": nxt["events"]["general"]},
            "diagnosis": nxt["events"]["diagnosis"],
        }

        lines.append("PRIOR_VISIT_ALL:")
        # lines.append(self._pretty(prior_payload))
        lines.append(self._dump_json(prior_payload, compact_json=compact_json))
        lines.append("")
        lines.append("NEXT_VISIT_GENERAL_DIAGNOSIS:")
        # lines.append(self._pretty(next_payload))
        lines.append(self._dump_json(next_payload, compact_json=compact_json))
        lines.append("")
        return "\n".join(lines)

    # -------------------------
    # Simple helpers
    # -------------------------
    @staticmethod

    def _event_text(ev: Dict[str, Any]) -> str:
        for k in ("name", "label", "description", "concept_name", "dx_name", "diagnosis", "icd_name", "title"):
            v = ev.get(k)
            if isinstance(v, str) and v.strip():
                return v.strip()
        return ""
    @classmethod
    def _filter_events_by_strings(cls, events: List[Dict[str, Any]], remove_strings: Optional[List[str]]) -> List[Dict[str, Any]]:
        """
        Remove events whose text contains ANY of remove_strings (case-insensitive substring match).
        """
        if not remove_strings:
            return events
        needles = [s.lower() for s in remove_strings if isinstance(s, str) and s.strip()]
        if not needles:
            return events

        kept = []
        for ev in events or []:
            txt = cls._event_text(ev).lower()
            if any(n in txt for n in needles):
                continue
            kept.append(ev)
        return kept

    # -------------------------
    # NEW: simple light transform
    # -------------------------
    def transform_sample_text_light(
        self,
        sample_id: str,
        task_mode: str,
        compact_json: bool = True,
        remove_diag_strings: Optional[List[str]] = None,
    ) -> str:
        """
        Lighter output:
          - diagnosis: single -> general + diagnosis
          - treatment: single -> diagnosis ONLY
          - prognosis: pair -> prior visit ONLY (general+diagnosis+treatment), no next visit
        remove_diag_strings:
          - remove diagnosis events by substring matching on event string
        """
        if task_mode not in ("diagnosis", "treatment", "prescription", "prognosis"):
            raise ValueError("task_mode must be one of: diagnosis, treatment, prescription, prognosis")
        if task_mode == "prescription":
            task_mode = "treatment"

        s = self.samples[sample_id]
        lines = [
            f"SAMPLE_ID:{s['sample_id']}",
            f"TASK_MODE:{task_mode}",
            f"PATIENT_ID:{s['patient_id']}",
            ""
        ]
        # single-visit
        if task_mode in ("diagnosis", "treatment"):
            if s["mode"] != "single":
                raise ValueError(f"task_mode={task_mode} requires single sample, got {s['mode']}")
            vr = s["visit_record"]
            # general_events = self._filter_events_by_strings(vr["events"]["general"], remove_diag_strings)
            # general = {
            #     "visit_attrs": vr["visit_attrs"],
            #     "general_events": general_events,
            # }
            diagnosis = self._filter_events_by_strings(vr["events"]["diagnosis"], remove_diag_strings)
            if task_mode == "diagnosis":
                payload = {"diagnosis": diagnosis}
                tag = "VISIT_DIAGNOSIS:"
            else:  # treatment -> diagnosis only
                payload = {"diagnosis": diagnosis}
                tag = "VISIT_DIAGNOSIS:"

            lines.append(tag)
            lines.append(self._dump_json(payload, compact_json=compact_json))
            lines.append("")
            return "\n".join(lines)

        # prognosis (pair) -> prior only
        if s["mode"] != "pair":
            raise ValueError(f"task_mode=prognosis requires pair sample, got {s['mode']}")

        prior = s["prior_visit"]
        prior_diag = self._filter_events_by_strings(prior["events"]["diagnosis"], remove_diag_strings)

        prior_payload = {
            # "general": {"visit_attrs": prior["visit_attrs"], "general_events": prior["events"]["general"]},
            "diagnosis": prior_diag,
            "treatment": prior["events"].get("treatment") or prior["events"].get("prescription") or [],
        }

        lines.append("PRIOR_VISIT:")
        lines.append(self._dump_json(prior_payload, compact_json=compact_json))
        lines.append("")
        return "\n".join(lines)
    # -------------------------
    # NEW: random sample excluding context events
    # -------------------------
# -------------------------
    # Helper: check whether a sample contains any forbidden events
    def _sample_has_any_forbidden_event(
        self,
        sample: Dict[str, Any],
        forbidden_events: Optional[List[str]],
        search_scope: str = "all",   # all|diagnosis|treatment|prescription|general
        match_mode: str = "exact",   # exact|substring
    ) -> bool:
        if not forbidden_events:
            return False
        needles = [x.strip().lower() for x in forbidden_events if isinstance(x, str) and x.strip()]
        if not needles:
            return False

        def events_from(vr: Dict[str, Any]) -> List[Dict[str, Any]]:
            if search_scope == "all":
                return vr.get("events_raw") or []
            return (vr.get("events") or {}).get(search_scope) or []

        def hit(ev: Dict[str, Any]) -> bool:
            t = self._event_text(ev).strip().lower()
            if not t:
                return False
            return (t in needles) if match_mode == "exact" else any(n in t for n in needles)

        if sample.get("mode") == "single":
            vr = sample.get("visit_record") or {}
            return any(hit(ev) for ev in events_from(vr))

        if sample.get("mode") == "pair":
            for vr in (sample.get("prior_visit") or {}, sample.get("next_visit") or {}):
                if any(hit(ev) for ev in events_from(vr)):
                    return True
        return False

    def random_sample_excluding_forbidden_events(
        self,
        forbidden_events: List[str],
        mode: Optional[str] = None,
        search_scope: str = "all",
        match_mode: str = "exact",
        max_tries: Optional[int] = None,
        seed: Optional[int] = None,
    ) -> str:
        if self.sample_ids is None or len(self.sample_ids) == 0:
            raise ValueError("No samples built. Call build_samples() first.")

        cand = list(self.sample_ids) if mode is None else [
            sid for sid in self.sample_ids if self.samples[sid].get("mode") == mode
        ]
        if not cand:
            raise ValueError(f"No candidate samples for mode={mode}")

        rng = np.random.default_rng(seed)
        if max_tries is None:
            max_tries = len(cand)

        # try without replacement
        picks = rng.choice(cand, size=min(max_tries, len(cand)), replace=False)
        for sid in picks:
            if not self._sample_has_any_forbidden_event(self.samples[sid], forbidden_events, search_scope, match_mode):
                # guarantee
                assert not self._sample_has_any_forbidden_event(
                    self.samples[sid], forbidden_events, search_scope, match_mode
                )
                return sid

        raise ValueError("Cannot find a sample excluding forbidden_events.")


    def sample_event_texts(
        self,
        sid: str,
        n: int,
        category: str = "diagnosis",     # diagnosis|treatment|prescription|general|all
        seed: Optional[int] = None,
        dedup: bool = True,
    ) -> List[str]:
        if sid not in self.samples:
            raise KeyError(f"Unknown sample_id: {sid}")
        if n <= 0:
            return []
        s = self.samples[sid]
        cat = (category or "diagnosis").lower().strip()

        def evs(vr: Dict[str, Any]) -> List[Dict[str, Any]]:
            if cat == "all":
                return vr.get("events_raw") or []
            return (vr.get("events") or {}).get(cat) or []

        if s.get("mode") == "single":
            all_events = evs(s.get("visit_record") or {})
        else:
            all_events = evs(s.get("prior_visit") or {}) + evs(s.get("next_visit") or {})
        texts: List[str] = []
        seen = set()
        for ev in all_events:
            t = self._event_text(ev).strip()
            if not t:
                continue
            k = t.lower()
            if dedup and k in seen:
                continue
            seen.add(k)
            texts.append(t)
        if not texts:
            return []
        rng = np.random.default_rng(seed)
        if n >= len(texts):
            return texts
        idx = rng.choice(len(texts), size=n, replace=False)
        return [texts[i] for i in idx]

if __name__ == "__main__":
    from pathlib import Path
    import argparse
    CURRENT_DIR = Path(__file__).resolve().parent
    print(CURRENT_DIR)
    os.chdir(CURRENT_DIR)

    parser = argparse.ArgumentParser(description="Smoke-check EHRLoader functions.")
    parser.add_argument(
        "--metadata-path",
        default="../../demo_ehr_dataset/mimic-iii/metadata.csv",
        help="Path to metadata CSV.",
    )
    parser.add_argument(
        "--event-dir",
        default="../../demo_ehr_dataset/mimic-iii/visit_level_events",
        help="Directory containing event parquet chunks.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Random seed used in sampling checks.",
    )
    args = parser.parse_args()
    loader = EHRLoader(metadata_path=args.metadata_path, event_dir=args.event_dir)
    
    # Check 1: build single samples
    single_samples = loader.build_samples(mode="single")
    assert len(single_samples) > 0, "No single samples built."
    sid_single = single_samples[0]["sample_id"]
    print(f"[Check] single sample_id: {sid_single}")
    _ = loader.transform_sample_text(sid_single, task_mode="diagnosis")
    _ = loader.transform_sample_text(sid_single, task_mode="treatment")
    _ = loader.transform_sample_text_light(sid_single, task_mode="diagnosis")
    _ = loader.transform_sample_text_light(sid_single, task_mode="treatment")

    # Check 2: build pair samples (if any)
    pair_samples = loader.build_samples(mode="pair")
    if pair_samples:
        sid_pair = pair_samples[0]["sample_id"]
        print(f"[Check] pair sample_id: {sid_pair}")
        _ = loader.transform_sample_text(sid_pair, task_mode="prognosis")
        _ = loader.transform_sample_text_light(sid_pair, task_mode="prognosis")
    else:
        print("[Warn] No pair samples; skipping pair checks.")

    # Check 3: random sample exclusion
    single_samples = loader.build_samples(mode="single")
    try:
        sid_ok = loader.random_sample_excluding_forbidden_events(
            forbidden_events=["__nonexistent_event__"],
            mode="single",
            search_scope="all",
            match_mode="exact",
            seed=args.seed,
        )
        print(f"[Check] random_sample_excluding_forbidden_events -> {sid_ok}")
    except Exception as exc:
        print(f"[Warn] random_sample_excluding_forbidden_events failed: {exc}")

    # Check 4: sample event texts
    texts = loader.sample_event_texts(sid_single, n=3, category="diagnosis", seed=args.seed)
    print(f"[Check] sample_event_texts (diagnosis, n=3) -> {len(texts)} items")
