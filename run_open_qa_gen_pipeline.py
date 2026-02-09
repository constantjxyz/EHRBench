import os
import json
import time
import argparse
import hashlib
from typing import List, Dict, Any, Optional, Literal
from collections import Counter, defaultdict
import random

from llm.hf_client import HFClient
from prompting.runner import run_instruction_prompt
from utils.common import banner, log, write_jsonl
from utils.parse.extract_json import parse_json_with_key
from utils.parse.parse_open_qa import OpenQARecord
from config.open_qa_gen_config import PipelineConfig
from prompting.prompts.open_qa_gen_prompt import (
    PROGNOSIS_OPEN_QA_REASON_PROMPT,
    DIAGNOSIS_OPEN_QA_REASON_PROMPT,
    PRESCRIPTION_OPEN_QA_REASON_PROMPT,
)

TaskType = Literal["prognosis", "diagnosis", "treatment"]

LLM_USAGE = {
    "n_calls": 0,
    "prompt_tokens": 0,
    "completion_tokens": 0,
    "total_tokens": 0,
}
ERROR_STATS = {
    "llm_fail": 0,
    "parse_fail": 0,
    "record_fail": 0,
    "skip_not_enough_events": 0,
    "skip_missing_fields": 0,
}


def load_selected_samples(cfg: PipelineConfig) -> List[Dict[str, Any]]:
    selected, sample_idx = [], 0
    with open(cfg.input_jsonl, "r") as f:
        for line in f:
            obj = json.loads(line)
            if obj.get("record_type") != "sample":
                continue
            if cfg.in_range(sample_idx):
                selected.append(obj)
                if cfg.max_samples is not None and len(selected) >= cfg.max_samples:
                    break
            sample_idx += 1
    return selected


def save_outputs_by_version(
    cfg: PipelineConfig,
    records: List[Dict[str, Any]],
    run_meta: Dict[str, Any],
) -> None:
    """
    Save 3 jsonl files: version1..version3 under <output_root>/open_qa/.
    Each file contains:
      [run_meta, ...records_for_that_version]
    """
    out_root = cfg.output_root()
    os.makedirs(out_root, exist_ok=True)

    grouped = defaultdict(list)
    for r in records:
        v = int(r.get("version", 1))
        grouped[v].append(r)

    out_dir = os.path.join(out_root)
    os.makedirs(out_dir, exist_ok=True)

    # for v in range(1, cfg.n_versions + 1):
    #     out_path = os.path.join(out_dir, f"version{v}.jsonl")
    #     write_jsonl(out_path, [run_meta, *grouped.get(v, [])])
    #     log(f"Saved {len(grouped.get(v, []))} → {out_path}", level="INFO")
    for v in sorted(grouped.keys()):
        out_path = os.path.join(out_dir, f"version{v}.jsonl")
        write_jsonl(out_path, [run_meta, *grouped.get(v, [])])
        log(f"Saved {len(grouped.get(v, []))} → {out_path}", level="INFO")



# =========================
# Context building helpers
# =========================
def _norm_list(xs) -> list[str]:
    """Non-empty, stripped string list."""
    out = []
    for x in (xs or []):
        s = str(x).strip()
        if s:
            out.append(s)
    return out


def _stable_seed(*parts: str) -> int:
    """
    Deterministic seed from strings.
    Ensures reproducibility across runs and avoids "always version1 starts with same event".
    """
    key = "|".join([p or "" for p in parts])
    h = hashlib.md5(key.encode("utf-8")).hexdigest()
    return int(h[:8], 16)


def _pick_three_events_shuffled(
    context_events: list,
    entity_1: str,  # 新增参数
    *,
    seed: int,
) -> list[str]:
    """
    Combine context_events + entity_1, shuffle, then take first 3.
    """
    items = _norm_list(context_events)
    
    # 添加 entity_1
    e1 = str(entity_1).strip()
    if e1:
        items.append(e1)
    
    # Shuffle
    rnd = random.Random(seed)
    rnd.shuffle(items)
    
    return items[:3]


def _rotate3(events3: list[str]) -> list[list[str]]:
    """
    3 versions where each event appears in positions 1/2/3 once:
    [e1,e2,e3], [e2,e3,e1], [e3,e1,e2]
    """
    if len(events3) != 3:
        return []
    e1, e2, e3 = events3
    return [
        [e1, e2, e3],
        [e2, e3, e1],
        [e3, e1, e2],
    ]


def _context_text(task: str, ctx_items: list[str]) -> Optional[str]:
    if not ctx_items:
        return None
    # numbered = " ".join([f"({i}) {item}." for i, item in enumerate(ctx_items, start=1)])
    numbered = ctx_items
    if task == "prognosis":
        return f"A patient has these events at the prior visit: {numbered}."
    if task in ("diagnosis", "treatment"):
        return f"A patient is diagnosed with these events at the current visit: {numbered}."
    return None


def _base_question(task: str, entity_2: str) -> Optional[str]:
    e2 = (entity_2 or "").strip()
    if not e2:
        return None
    if task == "prognosis":
        return f"Given the patient's prior visit, what may lead to diagnosis of '{e2}' in the next visit? Why?"
    if task == "diagnosis":
        return f"Given the patient's diagnoses, what may lead to diagnosis of '{e2}' in the same visit? Why?"
    if task == "treatment":
        return f"Given the patient's diagnoses, what may lead to prescription of treatment '{e2}' in the same visit? Why?"
    # if task == "prognosis":
    #     return f"QUESTION: Given the prior clinical history summarized above, what diagnosis is mostly like to be present or identified at the next visit? Why?"
    # if task == "diagnosis":
    #     return f"QUESTION: Based on the clinical context summarized above, what additional diagnosis is most likely to be present or identified during this visit? Why?"
    # if task == "treatment":
    #     return f"QUESTION: Given the clinical context summarized above, which treatment is most likely to be prescribed during this visit?"
    return None


# =========================
# Reason generation (LLM only)
# =========================
def _reason_prompt_by_task(task: TaskType) -> str:
    if task == "prognosis":
        return PROGNOSIS_OPEN_QA_REASON_PROMPT
    if task == "diagnosis":
        return DIAGNOSIS_OPEN_QA_REASON_PROMPT
    if task == "treatment":
        return PRESCRIPTION_OPEN_QA_REASON_PROMPT
    raise ValueError(f"Unknown task: {task}")


def safe_parse_reason(raw_text: str) -> Optional[str]:
    obj = parse_json_with_key(raw_text, key=None, max_tries=5)
    if not isinstance(obj, dict):
        return None
    r = obj.get("reason", "")
    if not isinstance(r, str) or not r.strip():
        return None
    return r.strip()


def generate_reason_only(
    client: HFClient,
    instruction: str,
    rel: Dict[str, Any],
    open_questions: List[str],   # ✅ 新增
    debug: bool,
) -> Optional[str]:
    rel_min = {
        "open_questions": [str(q).strip() for q in (open_questions or []) if str(q).strip()],  # ✅
        "entity_1": str(rel.get("entity_1", "")).strip(),
        "entity_2": str(rel.get("entity_2", "")).strip(),
        "relation": str(rel.get("relation", "")).strip(),
        "rationale": str(rel.get("rationale", "")).strip(),
        "entity_1_definition": str(rel.get("entity_1_definition", "")).strip(),
        "entity_2_definition": str(rel.get("entity_2_definition", "")).strip(),
    }

    input_text = json.dumps(rel_min, ensure_ascii=False, indent=2)

    if debug:
        print("=== REASON PROMPT ===")
        print(instruction)
        print("=== REASON INPUT ===")
        print(input_text)

    try:
        out = run_instruction_prompt(client, instruction=instruction, input_text=input_text)
    except Exception as e:
        ERROR_STATS["llm_fail"] += 1
        log(f"[LLM ERROR] {e}", level="WARN")
        return None

    raw_text = out.get("text", "")
    usage = out.get("usage", {}) or {}
    try:
        if usage:
            LLM_USAGE["n_calls"] += 1
            for k in ["prompt_tokens", "completion_tokens", "total_tokens"]:
                LLM_USAGE[k] += int(usage.get(k, 0) or 0)
    except Exception:
        pass

    if debug:
        log(raw_text, level="DEBUG")

    reason = safe_parse_reason(raw_text)
    if reason is None:
        ERROR_STATS["parse_fail"] += 1
        log("Failed to parse reason JSON", level="WARN")
        return None

    return reason



# =========================
# Per base_question processing
# =========================
def process_base_question(
    cfg: PipelineConfig,
    client: HFClient,
    sample: Dict[str, Any],
    qa: Dict[str, Any],
    relation_map: Dict[str, Dict[str, Any]],
    reason_instruction: str,
) -> List[Dict[str, Any]]:
    sid = str(sample.get("sample_id", "unknown")).strip()
    base_qid = str(qa.get("base_question_id", "")).strip()
    rid = str(qa.get("relation_id", "")).strip()

    if not sid or not base_qid or not rid or rid not in relation_map:
        return []

    rel = relation_map[rid]
    entity_1 = str(rel.get("entity_1", "")).strip()
    entity_2 = str(rel.get("entity_2", "")).strip()
    if not entity_1 or not entity_2:
        ERROR_STATS["skip_missing_fields"] += 1
        return []

    # 1) shuffle context_events + entity_1, then pick 3 events
    seed = _stable_seed(sid, base_qid, rid, cfg.task)
    if cfg.task == 'treatment':
        events3 = _pick_three_events_shuffled(
            sample.get("context_events") or [], 
            entity_1=entity_2,  # 传入 entity_1
            seed=seed
        )
    else:
        events3 = _pick_three_events_shuffled(
            sample.get("context_events") or [], 
            entity_1=entity_1,  # 传入 entity_1
            seed=seed
        )
    
    if len(events3) != 3:
        ERROR_STATS["skip_not_enough_events"] += 1
        if cfg.debug:
            log(f"[DEBUG] Sample {sid} base_q {base_qid}: only {len(events3)} events after combining context_events + entity_1", level="WARN")
        return []

    # 2) build 3 rotated versions
    # versions = _rotate3(events3)
    # print(events3)
    versions = [events3]
    # print(versions)
    if not versions:
        ERROR_STATS["skip_not_enough_events"] += 1
        return []

    # 3) base question (local, no LLM)
    if cfg.task == 'treatment':
        bq = _base_question(cfg.task, entity_1)
    else:
        bq = _base_question(cfg.task, entity_2)
    if not bq:
        ERROR_STATS["skip_missing_fields"] += 1
        return []

    # 4) reason (LLM once, shared)
    open_questions: List[str] = []
    ctx = _context_text(cfg.task, versions[0])
    open_questions = [f"{ctx} {bq}".strip()]
    # for ctx_items in versions:
    #     print(ctx_items)
    #     ctx = _context_text(cfg.task, ctx_items)
    #     print(ctx)
    #     if not ctx:
    #         break
    #     open_questions.append(f"{ctx} {bq}".strip())

    reason = generate_reason_only(
        client=client,
        instruction=reason_instruction,
        rel=rel,
        open_questions = open_questions,
        debug=cfg.debug,
    )
    if not reason:
        return []

    # 5) emit 3 records
    out_records: List[Dict[str, Any]] = []
    for v, ctx_items in enumerate(versions, start=1):
        ctx = _context_text(cfg.task, ctx_items)
        if not ctx:
            continue

        open_q = f"{ctx} {bq}".strip()

        try:
            rec = OpenQARecord(
                sample_id=sid,
                base_question_id=base_qid,
                relation_id=rid,
                task=cfg.task,
                version=v,  # 1..3
                entity_1=entity_1,
                entity_2=entity_2,
                relation=str(rel.get("relation", "")).strip(),
                open_question=open_q,
                answer=entity_1 if cfg.task != 'treatment' else entity_2,   # hard constraint
                reason=reason,
            ).model_dump()
            out_records.append(rec)
        except Exception as e:
            ERROR_STATS["record_fail"] += 1
            log(f"[RECORD ERROR] sample={sid} base_q={base_qid} relation_id={rid}: {e}", level="WARN")
            continue

    return out_records


# =========================
# Pipeline
# =========================
def run_pipeline(cfg: PipelineConfig) -> None:
    banner("OPEN QA GENERATION PIPELINE (3 ROTATIONS + LLM REASON ONLY)")
    t0 = time.time()

    client = HFClient(
        model_name_or_path=cfg.model_path,
        max_new_tokens=cfg.qa_gen_max_tokens,
        do_sample=cfg.do_sample,
        temperature=cfg.temperature,
        top_p=cfg.top_p,
        stop_words_list=cfg.stop_words,
    )
    # client = None

    reason_instruction = _reason_prompt_by_task(cfg.task)

    samples = load_selected_samples(cfg)
    all_records: List[Dict[str, Any]] = []
    stats = Counter()

    for i, sample in enumerate(samples):
        sid = sample.get("sample_id", "unknown")

        if cfg.verbose and i % cfg.log_every_samples == 0:
            elapsed = time.time() - t0
            eta = (elapsed / max(i, 1)) * (len(samples) - i)
            log(
                f"[PROGRESS] {i+1}/{len(samples)} sample={sid} "
                f"elapsed={elapsed:.1f}s eta~{eta:.1f}s",
                level="INFO",
            )

        relation_map = {
            str(r.get("relation_id")): r
            for r in (sample.get("verified_relations", []) or [])
            if r.get("relation_id") is not None
        }

        for qa in sample.get("base_questions", []) or []:
            recs = process_base_question(cfg, client, sample, qa, relation_map, reason_instruction)
            all_records.extend(recs)
            for r in recs:
                stats[f"version{r['version']}"] += 1

    run_meta = {
        "record_type": "meta",
        "pipeline": "open_qa_generation_rotation3_reason_only",
        "task": cfg.task,
        "prefix": cfg.prefix,
        "total_elapsed_sec": time.time() - t0,
        "llm_usage": dict(LLM_USAGE),
        "error_stats": dict(ERROR_STATS),
        "counts": dict(stats),
        "range": {"start": cfg.start, "end": cfg.end, "max_samples": cfg.max_samples},
        "timestamp": time.time(),
    }

    save_outputs_by_version(cfg, all_records, run_meta)
    banner("PIPELINE COMPLETED")


def parse_args():
    p = argparse.ArgumentParser(description="Open QA Generation Pipeline (3 rotations + LLM reason only)")
    p.add_argument("--input_jsonl", type=str)
    p.add_argument("--output_dir", type=str)
    p.add_argument("--prefix", type=str)
    p.add_argument("--task", choices=["prognosis", "diagnosis", "treatment"])
    p.add_argument("--start", type=int)
    p.add_argument("--end", type=int)
    p.add_argument("--max_samples", type=int)
    p.add_argument("--debug", action="store_true")
    return p.parse_args()


def apply_cli_overrides(cfg: PipelineConfig, args: argparse.Namespace):
    if args.input_jsonl:
        cfg.input_jsonl = args.input_jsonl
    if args.output_dir:
        cfg.output_dir = args.output_dir
    if args.prefix:
        cfg.prefix = args.prefix
    if args.task:
        cfg.task = args.task
    if args.start is not None:
        cfg.start = args.start
    if args.end is not None:
        cfg.end = args.end
    if args.max_samples is not None:
        cfg.max_samples = args.max_samples
    if args.debug:
        cfg.debug = True


def main():
    cfg = PipelineConfig()
    args = parse_args()
    apply_cli_overrides(cfg, args)
    run_pipeline(cfg)


if __name__ == "__main__":
    main()
