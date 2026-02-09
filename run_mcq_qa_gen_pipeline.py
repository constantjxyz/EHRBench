# run_qa_gen_pipeline.py
import os
import json
import time
import argparse
from typing import List, Dict, Any, Optional, Literal, Tuple
from collections import Counter, defaultdict

from config.mcq_qa_gen_config import PipelineConfig, TaskType
from llm.hf_client import HFClient
from prompting.runner import run_instruction_prompt
from prompting.prompts.mcq_qa_gen_prompt import PROGNOSIS_MCQ_QUESTION_GEN_PROMPT, DIAGNOSIS_MCQ_QUESTION_GEN_PROMPT, PRESCRIPTION_MCQ_QUESTION_GEN_PROMPT
from utils.common import banner, log, write_jsonl, stable_seed
from utils.parse.parse_mcq import MCQRecord, build_choice_perms, build_distractor_types, apply_perm, safe_parse_questions


LETTERS = ["A", "B", "C", "D", "E", "F"]
LLM_USAGE = {
    "n_calls": 0,
    "prompt_tokens": 0,
    "completion_tokens": 0,
    "total_tokens": 0,
}
ERROR_STATS = {
    "llm_fail": 0,
    "parse_fail": 0,
    "mcq_fail": 0,
}

def print_cfg(cfg: Any, title: str = "PIPELINE CONFIG") -> None:
    """
    Print all fields in cfg in a readable, stable order.

    - Works for dataclass-like objects and normal classes.
    - Falls back to printing dir(cfg) if __dict__ is missing.
    """
    banner(title)

    # Prefer __dict__ (most config classes)
    data = getattr(cfg, "__dict__", None)
    if isinstance(data, dict) and data:
        for k in sorted(data.keys()):
            v = data[k]
            try:
                text = json.dumps(v, ensure_ascii=False, indent=2, default=str)
            except Exception:
                text = str(v)
            print(f"{k}: {text}")
        return

    # Fallback: print public attributes
    keys = [k for k in dir(cfg) if not k.startswith("_")]
    for k in sorted(keys):
        try:
            v = getattr(cfg, k)
        except Exception:
            continue
        if callable(v):
            continue
        try:
            text = json.dumps(v, ensure_ascii=False, indent=2, default=str)
        except Exception:
            text = str(v)
        print(f"{k}: {text}")


def generate_question_versions(
    *,
    client: HFClient,
    task: TaskType,
    sample_context: str,
    instruction: str,
    n_versions: int,
    debug: bool,
) -> Optional[List[str]]:

    if task == "prognosis":
        question_text = "Given the prior clinical history summarized above, which diagnosis is most likely to be present or identified at the next visit?"
        input_text = (
            f"CONTEXT: At the prior visit, the patient had a history that included {sample_context}. \n"
            f"{question_text}"
        )
    elif task == "diagnosis":
        question_text = "QUESTION: Based on the clinical context summarized above, which additional diagnosis is most likely to be present or identified during this visit?"
        input_text = (
            f"CONTEXT: At the current visit, the patient's clinical diagnoses include {sample_context}. \n"
            f"{question_text}"
        )
    elif task == "prescription":
        # question_text = "QUESTION: Given the clinical context summarized above, which treatment is most likely to be prescribed during this visit?"
        question_text = "QUESTION: Given the clinical context summarized above, which treatment is most likely to be prescribed during this visit?"
        input_text = (
            f"CONTEXT: At the current visit, the patient's clinical diagnoses include {sample_context}. \n"
            f"{question_text}"
        )
    if debug:
        print(instruction)
        print(input_text)
        
    try:
        out = run_instruction_prompt(
            client,
            instruction=instruction,
            input_text=input_text,
        )

    except Exception as e:
        ERROR_STATS["llm_fail"] += 1
        log(f"[LLM ERROR] {e}", level="WARN")
        return None

    raw_text = out.get("text", "")
    usage = out.get("usage", {})
    
    try:
        if usage:
            LLM_USAGE["n_calls"] += 1
            for k in ["prompt_tokens", "completion_tokens", "total_tokens"]:
                LLM_USAGE[k] += usage.get(k, 0)
    except Exception:
        pass

    if debug:
        log(raw_text, level="DEBUG")

    questions = safe_parse_questions(raw_text, n_versions, question=question_text)
    if questions is None:
        ERROR_STATS["parse_fail"] += 1
        log("Failed to parse question_versions", level="WARN")
        return None

    return questions

def process_base_question(
    cfg: PipelineConfig,
    client: HFClient,
    sample_id: str,
    qa: Dict[str, Any],
    relation_map: Dict[str, Dict[str, Any]],
    context_events: List[str],
    instruction: str,
) -> List[Dict[str, Any]]:

    try:
        base_qid = qa.get("base_question_id")
        relation_id = qa.get("relation_id")
        answer = qa.get("answer")
        distractors = qa.get("distractors", [])

        if not base_qid or not relation_id or not answer:
            return []

        if relation_id not in relation_map:
            return []

        if len(distractors) < cfg.min_distractors:
            return []

        rel = relation_map[relation_id]
        if cfg.task == "prescription":
            sample_context = "; ".join(context_events + [rel["entity_2"]])
        else:
            sample_context = "; ".join(context_events + [rel["entity_1"]])

        questions = generate_question_versions(
            client=client,
            task=cfg.task,
            sample_context=sample_context,
            instruction=instruction,
            n_versions=cfg.n_question_versions,
            debug=cfg.debug,
        )
        if not questions:
            return []

        distractor_types = build_distractor_types(distractors)
        records = []

        for n in cfg.choice_counts:
            if len(distractors) < n - 1:
                continue

            perms = build_choice_perms(
                n,
                stable_seed(sample_id, base_qid, relation_id),
            )

            for v in range(n):
                try:
                    fields = apply_perm(
                        answer,
                        distractors,
                        distractor_types,
                        perms[v],
                        n,
                    )
                    rec = MCQRecord(
                        sample_id=sample_id,
                        base_question_id=base_qid,
                        question_id=f"{sample_id};{base_qid};{n}choice;v{v+1}",
                        task=cfg.task,
                        relation_id=relation_id,
                        question_type=f"{n}choice",
                        version=v + 1,
                        question=questions[v],
                        **fields,
                    ).model_dump()
                    records.append(rec)
                except Exception as e:
                    ERROR_STATS["mcq_fail"] += 1
                    log(
                        f"[MCQ ERROR] sample={sample_id} base_q={base_qid} "
                        f"{n}choice v{v+1}: {e}",
                        level="WARN",
                    )
                    continue

        return records

    except Exception as e:
        log(
            f"[BASE_QA ERROR] sample={sample_id} base_q={qa.get('base_question_id')} : {e}",
            level="WARN",
        )
        return []

# =========================
# IO helpers
# =========================
def load_selected_samples(cfg: PipelineConfig) -> List[Dict[str, Any]]:
    selected, sample_idx = [], 0
    with open(cfg.input_jsonl) as f:
        for line in f:
            obj = json.loads(line)
            if obj.get("record_type") != "sample":
                continue
            if cfg.in_range(sample_idx):
                selected.append(obj)
            sample_idx += 1
    return selected


def save_grouped_outputs(
    cfg: PipelineConfig,
    all_records: List[Dict[str, Any]],
    run_meta: Dict[str, Any],
):
    out_root = cfg.output_root()
    os.makedirs(out_root, exist_ok=True)

    grouped = defaultdict(list)
    for r in all_records:
        grouped[(r["question_type"], r["version"])].append(r)

    for (qtype, version), recs in grouped.items():
        out_path = os.path.join(out_root, qtype, f"version{version}.jsonl")
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        write_jsonl(out_path, [run_meta, *recs])
        log(f"Saved {len(recs)} → {out_path}", level="INFO")

# =========================
# Pipeline
# =========================
def run_pipeline(cfg: PipelineConfig) -> None:
    banner("MCQ QA GENERATION PIPELINE")
    t0 = time.time()

    client = HFClient(
        model_name_or_path=cfg.model_path,
        max_new_tokens=cfg.qa_gen_max_tokens,
        do_sample=cfg.do_sample,
        temperature=cfg.temperature,
        top_p=cfg.top_p,
        stop_words_list=cfg.stop_words,
    )
    samples = load_selected_samples(cfg)
    all_records = []
    stats = Counter()

    if cfg.task == 'prognosis':
        instruction = PROGNOSIS_MCQ_QUESTION_GEN_PROMPT
    elif cfg.task == "diagnosis":
        instruction = DIAGNOSIS_MCQ_QUESTION_GEN_PROMPT
    elif cfg.task == "prescription":
        instruction = PRESCRIPTION_MCQ_QUESTION_GEN_PROMPT
    else:
        raise ValueError(f"Task type error: {cfg.task}.")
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

        relation_map = {r["relation_id"]: r for r in sample.get("verified_relations", [])}

        for qa in sample.get("base_questions", []):
            recs = process_base_question(
                cfg=cfg,
                client=client,
                sample_id=sid,
                qa=qa,
                relation_map=relation_map,
                context_events=sample.get("context_events", []),
                instruction=instruction,
            )
            all_records.extend(recs)
            for r in recs:
                stats[r["question_type"]] += 1

    run_meta = {
        "record_type": "meta",
        "pipeline": "mcq_qa_generation",
        "task": cfg.task,
        "prefix": cfg.prefix,
        "total_elapsed_sec": time.time() - t0,
        "llm_usage": dict(LLM_USAGE),
        "error_stats": dict(ERROR_STATS),
        "question_type_counts": dict(stats),
        "range": {
            "start": cfg.start,
            "end": cfg.end,
            "max_samples": cfg.max_samples,
        },
        "timestamp": time.time(),
    }

    save_grouped_outputs(cfg, all_records, run_meta)
    banner("PIPELINE COMPLETED")


def parse_args():
    p = argparse.ArgumentParser(description="MCQ QA Generation Pipeline")
    p.add_argument("--debug", action="store_true")
    p.add_argument("--task", choices=["prognosis", "diagnosis", "prescription"])
    p.add_argument("--start", type=int)
    p.add_argument("--end", type=int)
    p.add_argument("--max_samples", type=int)
    p.add_argument("--prefix", type=str)
    p.add_argument("--out_dir", type=str)
    p.add_argument("--input_jsonl", type=str)
    p.add_argument("--dataset", choices=["mimic-iii", "mimic-iv", "promote"])
    return p.parse_args()


def apply_cli_overrides(cfg: PipelineConfig, args: argparse.Namespace):
    if args.debug:
        cfg.debug = True
    if args.dataset:
        cfg.dataset = args.dataset
    if args.task:
        cfg.task = args.task
    if args.out_dir:
        cfg.out_dir = args.out_dir
    if args.start is not None:
        cfg.start = args.start
    if args.end is not None:
        cfg.end = args.end
    if args.max_samples is not None:
        cfg.max_samples = args.max_samples
    if args.prefix is not None:
        cfg.prefix = args.prefix
    if args.input_jsonl:
        cfg.input_jsonl = args.input_jsonl


def main():
    cfg = PipelineConfig()
    args = parse_args()
    apply_cli_overrides(cfg, args)
    print_cfg(cfg)
    run_pipeline(cfg)


if __name__ == "__main__":
    main()
