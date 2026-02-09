from pydantic import BaseModel, ConfigDict, Field
from typing import Any, Dict, List, Optional, Literal, Iterable, Tuple
import json
import os
import re

from utils.parse.extract_json import extract_json_block
from utils.parse.medical_code import is_entity_name
from utils.parse.extract_json import parse_json_with_key


class Relation(BaseModel):
    """Relation model - must be defined before SampleOutput"""
    model_config = ConfigDict(extra="ignore")
    relation_id: str
    entity_1: str
    relation: str
    entity_2: str
    rationale: str


class Distractor(BaseModel):
    """Distractor model for QA"""
    model_config = ConfigDict(extra="ignore")
    entity_name: str
    type: Literal["reversed", "contradicted", "unrelated", "missing"]

    @classmethod
    def validate_entity_name(cls, v: Any) -> str:
        v = "" if v is None else str(v).strip()
        if not v:
            raise ValueError("empty distractor name")
        return v


class BaseQA(BaseModel):
    """Base QA model - must be defined before SampleOutput"""
    model_config = ConfigDict(extra="ignore")
    sample_id: str
    base_question_id: str
    answer: str
    topic: str
    relation_id: str
    distractors: List[Distractor]
    n_distractors: int


class SampleOutput(BaseModel):
    """
    SampleOutput model - references Relation and BaseQA.
    All referenced types are defined above, so no forward references needed.
    """
    model_config = ConfigDict(extra="ignore", populate_by_name=True)
    sample_id: str
    sample_idx: Optional[int] = None
    raw_relations: Optional[List[Relation]] = Field(default=None, alias="relations")
    verified_relations: Optional[List[Relation]] = None
    context_events: List[str] = None
    base_questions: Optional[List[BaseQA]] = Field(default=None, alias="base_qa")
    diversified_questions: Optional[Any] = None
    paraphrased_questions: Optional[Any] = None
    run_summary: Optional[Dict[str, Any]] = None


def _s(x: Any) -> str:
    return "" if x is None else str(x).strip()


def parse_base_questions(raw_text: str, max_tries: int = 10) -> Optional[List[Dict[str, Any]]]:
    """
    Accept:
      {"base_questions": [...]}
    Return: list[dict] or None
    """
    q = parse_json_with_key(raw_text, key="base_questions", max_tries=max_tries)
    if isinstance(q, list) and len(q) > 0:
        cleaned = [x for x in q if isinstance(x, dict)]
        return cleaned if cleaned else None
    return None


def merge_relation_outputs(
    json_paths: Iterable[str],
    merged_sample_id: str = "merged",
    dedup: bool = True,
    reset_relation_id: bool = True,
    output_path: str | None = None,
):
    """Merge SampleOutput objects from multiple JSON files."""
    def canon(x: str) -> str:
        return x.strip().lower()

    all_relations: List[Relation] = []
    seen = set()

    for path in json_paths:
        with open(path) as f:
            data = json.load(f)

        if isinstance(data, dict) and isinstance(data.get("results"), list):
            entries = data["results"]
        elif isinstance(data, list):
            entries = data
        else:
            continue

        for entry in entries:
            for r in entry.get("relations", []):
                key = (canon(r["entity_1"]), canon(r["relation"]), canon(r["entity_2"]))
                if dedup and key in seen:
                    continue
                seen.add(key)
                all_relations.append(Relation(**r))

    if reset_relation_id:
        for i, r in enumerate(all_relations):
            r.relation_id = str(i)

    merged = SampleOutput(
        sample_id=merged_sample_id,
        sample_idx=-1,
        raw_relations=all_relations,
        context_events=[]
    )

    if output_path:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        with open(output_path, "w") as f:
            json.dump(
                {"run_summary": {"merged": True}, "results": [merged.model_dump()]},
                f,
                indent=2
            )
        print(f"Combined json file saved to {output_path}")

    return merged


def dedup_relations(
    rels,
    key_fields=("entity_1", "relation", "entity_2"),
    max_relations=200,
    fill_rationale=False,
    require_all_keys=True,
    drop_self_loop=True,
):
    """Deduplicate extracted relations from LLM by key_fields with optional validation and rationale filling."""
    uniq, seen = [], set()
    for r in rels:
        if not isinstance(r, dict):
            raise TypeError(f"dedup_relations expects List[Dict], got {type(r)}")

        if require_all_keys and any(k not in r or r.get(k) in (None, "", []) for k in key_fields):
            continue

        if drop_self_loop and "entity_1" in r and "entity_2" in r:
            e1 = str(r["entity_1"]).strip().lower()
            e2 = str(r["entity_2"]).strip().lower()
            if e1 == e2:
                continue

        key = tuple(r.get(k) for k in key_fields)
        if key in seen:
            continue
        seen.add(key)

        if fill_rationale and not r.get("rationale"):
            r["rationale"] = "No explicit reasoning provided."

        uniq.append(r)
        if len(uniq) >= max_relations:
            break

    return uniq


def parse_relation_output(
    raw: str,
    max_tries: int = 5,
    allowed_relations: Optional[set] = None,
    fill_rationale: bool = True,
) -> Optional[Tuple[List[str], List[Dict[str, Any]]]]:
    """
    Parse BOTH context_events and relations from up to `max_tries` JSON blocks.

    Accepts:
      - {"context_events":[...], "relations":[...]}
      - (compat) {"context_events":[...], "raw_relations":[...]}
      - (compat) {"relations":[...]} -> context_events=[]
      - (compat) [ {...}, ... ]      -> context_events=[] and treat as relations list

    Returns:
      (context_events: List[str], relations: List[dict]) or None
    """
    if allowed_relations is None:
        allowed_relations = {"cause", "affect", "associate_with"}

    for i in range(max_tries):
        try:
            parsed = extract_json_block(raw, block_idx=i, max_blocks=max_tries)
            if isinstance(parsed, str):
                parsed = json.loads(parsed)

            context_events: List[str] = []
            rels_obj = None

            if isinstance(parsed, dict):
                ce = parsed.get("context_events", [])
                if isinstance(ce, list):
                    context_events = [str(x).strip() for x in ce if str(x).strip()]

                # Accept either "relations" or legacy "raw_relations"
                rels_obj = parsed.get("relations", None) or parsed.get("raw_relations", None)

            elif isinstance(parsed, list):
                rels_obj = parsed
            else:
                continue

            if not isinstance(rels_obj, list) or len(rels_obj) == 0:
                continue

            cleaned: List[Dict[str, Any]] = []
            for r in rels_obj:
                if not isinstance(r, dict):
                    continue

                e1, rel, e2 = r.get("entity_1"), r.get("relation"), r.get("entity_2")
                if not (isinstance(e1, str) and isinstance(rel, str) and isinstance(e2, str)):
                    continue

                e1s = e1.strip()
                e2s = e2.strip()

                # entity should be name, not medical code
                if not (is_entity_name(e1s) and is_entity_name(e2s)):
                    continue

                rel_norm = rel.strip()
                if rel_norm not in allowed_relations:
                    continue

                rr = {
                    "entity_1": e1s,
                    "relation": rel_norm,
                    "entity_2": e2s,
                    "rationale": r.get("rationale", ""),
                }

                if fill_rationale and not isinstance(rr["rationale"], str):
                    rr["rationale"] = ""
                if fill_rationale and rr["rationale"].strip() == "":
                    rr["rationale"] = "No explicit reasoning provided."

                cleaned.append(rr)

            if cleaned:
                if len(context_events) > 5:
                    context_events = context_events[:5]
                return context_events, cleaned

        except Exception:
            continue

    return None


def parse_relation(
    raw: str,
    max_tries: int = 5,
    allowed_relations: Optional[set] = None,
    fill_rationale: bool = True,
) -> Optional[List[Dict[str, Any]]]:
    """
    Backward compatible wrapper:
    ✅ returns ONLY relations list
    """
    parsed = parse_relation_output(
        raw=raw,
        max_tries=max_tries,
        allowed_relations=allowed_relations,
        fill_rationale=fill_rationale,
    )
    if parsed is None:
        return None
    _context_events, rels = parsed
    return rels


def _canon_text(x: Any) -> str:
    """Simple normalization for overlap check (exact match after normalization)."""
    s = "" if x is None else str(x).strip().lower()
    s = re.sub(r"\s+", " ", s)
    s = s.strip(" .,:;!?\"'()[]{}")
    return s


def _build_context_event_set(context_events: Optional[List[str]]) -> set:
    if not context_events:
        return set()
    return {_canon_text(e) for e in context_events if _canon_text(e)}


def finalize_relations(
    flat_relations: List[Dict[str, Any]],
    start_relation_id: int,
    context_events: Optional[List[str]] = None,
):
    """
    Final deduplication for relations extracted from single sample.

    Sanity check (your requirement):
    - If entity_1 OR entity_2 appears in context_events (after simple normalization),
      FILTER OUT that relation.
    """
    merged = dedup_relations(
        flat_relations,
        key_fields=("entity_1", "relation", "entity_2"),
        require_all_keys=True
    )

    ce_set = _build_context_event_set(context_events)

    cleaned, rid = [], start_relation_id
    for r in merged:
        if not all(k in r for k in ("entity_1", "relation", "entity_2", "rationale")):
            continue

        if ce_set:
            e1 = _canon_text(r.get("entity_1"))
            e2 = _canon_text(r.get("entity_2"))
            if e1 in ce_set or e2 in ce_set:
                continue

        r["relation_id"] = str(rid)
        rid += 1
        cleaned.append(r)

    return cleaned, rid
