#!/usr/bin/env python3
"""
run_open_qa_test.py

Open-QA evaluation with:
- Relation Coverage (RC): exact string match of pred_answer vs gold_answer
- Explanation Fidelity (EF):
  * reason-only: ROUGE-1/ROUGE-L + BERTScore-F1 (required if bertscore_model set)
  * answer+reason: same metrics on concatenated "ANSWER + REASON"
- Report BOTH:
  * metrics over ALL questions
  * metrics conditioned on RC==True (given_correct)
- Also compute ACROSS-VERSION mean/std for each metric.

Outputs (in out_dir):
- summary.json
- question_result.csv       (per base_question_id aggregates; includes conditional + all + answer+reason)
- version_summary.csv       (per version metrics)
- detail.jsonl              (all predictions & per-question scores)
"""

import os
import json
import time
import csv
import argparse
from typing import List, Dict, Any, Optional, Tuple
from collections import defaultdict, Counter

from llm.hf_client import HFClient
from prompting.runner import run_instruction_prompt
from prompting.prompts.eval_prompt import EVAL_OPEN_QA_INSTRUCTION
from utils.common import banner, log
from utils.parse.extract_json import parse_json_with_key
from config.hf_model_path import get_model_path
from config.open_qa_test_config import PipelineConfig
from utils.eval.eval_open_qa import _strip, rouge_1_f1, bertscore_f1_required, _mean, _std, save_openqa_reports, rouge_l_f1, _getf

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

def _fmt_seconds(sec: float) -> str:
    sec = float(sec or 0.0)
    if sec < 0:
        sec = 0.0
    m, s = divmod(int(sec + 0.5), 60)
    h, m = divmod(m, 60)
    if h > 0:
        return f"{h:d}h{m:02d}m{s:02d}s"
    return f"{m:d}m{s:02d}s"

def load_openqa_jsonl(
    path: str,
    cfg: PipelineConfig,
) -> Tuple[Optional[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    idx is the 0-based order of question records in this file (excluding meta).
    cfg.in_range(idx) decides whether to include.
    """
    meta = None
    rows: List[Dict[str, Any]] = []
    idx = 0

    with open(path, "r") as f:
        for line_no, line in enumerate(f, start=1):
            if not line.strip():
                continue
            obj = json.loads(line)

            rt = obj.get("record_type")
            if rt == "meta" and meta is None:
                meta = obj
                continue

            # accept open_question; also accept missing record_type as record
            if rt not in (None, "open_question", "question"):
                continue

            if not cfg.in_range(idx):
                idx += 1
                continue

            # Use line number as stable fallback ids if missing
            if not obj.get("sample_id"):
                obj["sample_id"] = f"{line_no}"
            if not obj.get("question_id"):
                obj["question_id"] = f"{line_no}"
            if not (obj.get("base_question_id") or obj.get("base_qid")):
                obj["base_question_id"] = f"{line_no}"

            rows.append(obj)
            idx += 1

            if cfg.max_samples is not None and len(rows) >= cfg.max_samples:
                break

    return meta, rows


# -----------------------------
# Prompt builder / parsing
# -----------------------------
def build_prompt(batch: List[Dict[str, Any]]) -> str:
    blocks = []
    for i, q in enumerate(batch, start=1):
        qq = _strip(q.get("open_question", q.get("question", "")))
        blocks.append(f"Question {i}:\n{qq}")
    return "\n\n".join(blocks) + "\n===================="


def parse_answers_and_reasons(
    raw: str,
    expected_len: int,
    max_tries: int = 5,
) -> Optional[Tuple[List[str], List[str]]]:
    answers = parse_json_with_key(raw, key="answers", max_tries=max_tries)
    reasons = parse_json_with_key(raw, key="reasons", max_tries=max_tries)

    if not (isinstance(answers, list) and isinstance(reasons, list)):
        return None
    if len(answers) != expected_len or len(reasons) != expected_len:
        return None

    ans = [_strip(a) for a in answers]
    rea = [_strip(r) for r in reasons]
    return ans, rea


def _qid(q: Dict[str, Any]) -> str:
    base = _strip(q.get("base_question_id", ""))
    pv = q.get("version", q.get("paraphrase_version", ""))
    return f"{base}_v{pv}" if base else _strip(q.get("question_id", ""))


# -----------------------------
# Core evaluation for one file-version
# -----------------------------
def evaluate_one_version_file(
    qas: List[Dict[str, Any]],
    eval_version: int,
    client: HFClient,
    batch_size: int,
    max_repeat: int,
    debug: bool = False,
    bertscore_model: Optional[str] = None,
    verbose: bool = True,
    log_every_batches: int = 1,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    usage_acc: Dict[str, Any] = {
        "n_calls": 0,
        "total_tokens": 0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "time_sec": 0.0,
        "wall_time_sec": 0.0,
        "bertscore_model": bertscore_model,
        "bertscore_reason_n": 0,
        "bertscore_answer_reason_n": 0,
    }

    batches = [qas[i:i + batch_size] for i in range(0, len(qas), batch_size)]
    per_q: List[Dict[str, Any]] = []

    # BERTScore fill lists
    preds_reason: List[str] = []
    golds_reason: List[str] = []
    idx_reason: List[int] = []

    preds_ar: List[str] = []
    golds_ar: List[str] = []
    idx_ar: List[int] = []

    t0_all = time.time()
    batch_wall_times: List[float] = []
    total_batches = len(batches)
    for bidx, batch in enumerate(batches, start=1):
        batch_t0 = time.time()
        # if verbose and (bidx % max(1, int(log_every_batches)) == 0):
        #     log(f"[openqa v{eval_version}] Batch {bidx}/{len(batches)}", level="INFO")

        prompt = build_prompt(batch)

        parsed: Optional[Tuple[List[str], List[str]]] = None
        last_raw = ""

        for attempt in range(1, max_repeat + 1):
            t0 = time.time()
            out = run_instruction_prompt(
                client,
                instruction=EVAL_OPEN_QA_INSTRUCTION,
                input_text=prompt,
            )
            if debug or bidx < 2:
                print(EVAL_OPEN_QA_INSTRUCTION)
                print(prompt)
            dt = time.time() - t0

            raw = out.get("text", "")
            last_raw = raw

            usage = out.get("usage", None)
            usage_acc["n_calls"] += 1
            usage_acc["time_sec"] += float(dt)
            if isinstance(usage, dict):
                usage_acc["total_tokens"] += int(usage.get("total_tokens", 0) or 0)
                usage_acc["prompt_tokens"] += int(usage.get("prompt_tokens", 0) or 0)
                usage_acc["completion_tokens"] += int(usage.get("completion_tokens", 0) or 0)

            if debug or bidx < 2:
                print("=== OUTPUT ===")
                print(raw)

            parsed = parse_answers_and_reasons(raw, expected_len=len(batch), max_tries=5)
            if parsed is not None:
                break

        if parsed is None:
            answers = [""] * len(batch)
            reasons = [""] * len(batch)
            if debug:
                log(f"[openqa v{eval_version}] parse failed after {max_repeat} attempts", level="ERROR")
                log(last_raw, level="DEBUG")
        else:
            answers, reasons = parsed

        for q, pa, pr in zip(batch, answers, reasons):
            gold_a = _strip(q.get("answer", ""))
            gold_r = _strip(q.get("reason", ""))

            pred_a = _strip(pa)
            pred_r = _strip(pr)

            # RC: exact answer match
            coverage = (pred_a == gold_a) and (gold_a != "")

            # EF: reason-only rouge
            r1 = rouge_1_f1(pred_r, gold_r)
            rl = rouge_l_f1(pred_r, gold_r)

            # EF: answer+reason rouge (punish wrong answer)
            gold_ar = f"ANSWER: {gold_a}\nREASON: {gold_r}".strip()
            pred_ar = f"ANSWER: {pred_a}\nREASON: {pred_r}".strip()
            ar_r1 = rouge_1_f1(pred_ar, gold_ar)
            ar_rl = rouge_l_f1(pred_ar, gold_ar)

            rec = {
                "sample_id": _strip(q.get("sample_id", "")),
                "base_question_id": _strip(q.get("base_question_id", "")),
                "relation_id": _strip(q.get("relation_id", "")),
                "task": _strip(q.get("task", "")),
                "paraphrase_version": int(q.get("version", q.get("paraphrase_version", 0)) or 0),
                "eval_version": int(eval_version),

                "question_id": _qid(q),

                "gold_answer": gold_a,
                "pred_answer": pred_a,
                "relation_coverage": bool(coverage),

                "gold_reason": gold_r,
                "pred_reason": pred_r,

                # reason-only metrics
                "rouge1_f1": float(r1),
                "rougeL_f1": float(rl),
                "bertscore_f1": 0.0,  # default numeric

                # answer+reason metrics
                "rouge1_f1_answer_reason": float(ar_r1),
                "rougeL_f1_answer_reason": float(ar_rl),
                "bertscore_f1_answer_reason": 0.0,  # default numeric
            }

            per_q.append(rec)
            rec_idx = len(per_q) - 1

            # BERTScore (reason-only): if gold_reason exists.
            # If pred_reason empty => keep 0.0 (no call needed).
            if bertscore_model and gold_r and pred_r:
                idx_reason.append(rec_idx)
                preds_reason.append(pred_r)
                golds_reason.append(gold_r)

            # BERTScore (answer+reason): usually always has content; still skip if gold empty
            if bertscore_model and gold_ar and pred_ar:
                idx_ar.append(rec_idx)
                preds_ar.append(pred_ar)
                golds_ar.append(gold_ar)
        
        batch_wall = time.time() - batch_t0
        batch_wall_times.append(float(batch_wall))
        if verbose and (bidx % max(1, int(log_every_batches)) == 0 or bidx == 1 or bidx == total_batches):
            avg_batch = sum(batch_wall_times) / max(1, len(batch_wall_times))
            remaining = total_batches - bidx
            eta_sec = remaining * avg_batch

            done_q = min(bidx * batch_size, len(qas))
            total_q = len(qas)

            log(
                f"[openqa v{eval_version}] Batch {bidx}/{total_batches} | "
                f"done_q={done_q}/{total_q} | "
                f"batch_wall={_fmt_seconds(batch_wall)} | "
                f"avg_batch={_fmt_seconds(avg_batch)} | "
                f"ETA={_fmt_seconds(eta_sec)}",
                level="INFO",
            )     
        

    # BERTScore compute (required if bertscore_model set)
    if bertscore_model:
        if preds_reason and golds_reason:
            bs = bertscore_f1_required(preds_reason, golds_reason, model_type=bertscore_model)
            usage_acc["bertscore_reason_n"] = int(len(bs))
            for i_rec, f1 in zip(idx_reason, bs):
                per_q[i_rec]["bertscore_f1"] = float(f1)
        else:
            usage_acc["bertscore_reason_n"] = 0

        if preds_ar and golds_ar:
            bs_ar = bertscore_f1_required(preds_ar, golds_ar, model_type=bertscore_model)
            usage_acc["bertscore_answer_reason_n"] = int(len(bs_ar))
            for i_rec, f1 in zip(idx_ar, bs_ar):
                per_q[i_rec]["bertscore_f1_answer_reason"] = float(f1)
        else:
            usage_acc["bertscore_answer_reason_n"] = 0

    usage_acc["wall_time_sec"] = float(time.time() - t0_all)
    return per_q, usage_acc


# -----------------------------
# CLI overrides
# -----------------------------
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--task", type=str, default=None, choices=["prognosis", "diagnosis", "treatment", "treatment"])
    p.add_argument("--dataset", type=str, default=None, choices=["mimic-iii", "mimic-iv", "promote"])
    p.add_argument("--model_name", type=str, default=None,)
    p.add_argument("--model_path", type=str, default=None, help="Override model_path directly (higher priority than --model_name).")
    p.add_argument("--qa_file", type=str, default=None)
    p.add_argument("--run_versions", type=str, default="")
    p.add_argument("--out_dir", type=str, default="./")

    p.add_argument("--max_new_tokens", type=int, default=-1)
    p.add_argument("--stop_words", type=str, default="")

    p.add_argument("--batch_size", type=int, default=-1)
    p.add_argument("--max_repeat", type=int, default=-1)

    p.add_argument("--start", type=int, default=-1)
    p.add_argument("--end", type=int, default=-1)
    p.add_argument("--max_samples", type=int, default=-1)
    p.add_argument("--run_idx", type=str, default="", help="Comma-separated indices; overrides start/end")

    p.add_argument("--debug", action="store_true")
    p.add_argument("--do_sample", action="store_true")
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--top_p", type=float, default=1.0)

    p.add_argument("--bertscore_model", type=str, default="")
    return p.parse_args()


def apply_cli_overrides(cfg: PipelineConfig, args: argparse.Namespace):
    if args.task is not None:
        cfg.task = args.task
    if args.dataset is not None:
        cfg.dataset = args.dataset
    if args.qa_file.strip():
        cfg.qa_file = args.qa_file.strip()
    if args.out_dir.strip():
        cfg.out_dir = args.out_dir.strip()
    if args.run_versions.strip():
        cfg.run_versions = [int(x) for x in args.run_versions.split(",") if str(x).strip()]

    if args.model_path is not None:
        cfg.model_path = args.model_path
    elif args.model_name is not None:
        cfg.model_path = get_model_path(args.model_name)
    if args.max_new_tokens and args.max_new_tokens > 0:
        cfg.max_new_tokens = int(args.max_new_tokens)

    if args.stop_words.strip():
        cfg.stop_words = [x for x in args.stop_words.split(",") if x.strip()]

    if args.batch_size and args.batch_size > 0:
        cfg.batch_size = int(args.batch_size)
    if args.max_repeat and args.max_repeat > 0:
        cfg.max_repeat = int(args.max_repeat)

    if args.run_idx.strip():
        cfg.run_idx = [int(x) for x in args.run_idx.split(",") if str(x).strip()]
    else:
        if args.start >= 0:
            cfg.start = int(args.start)
        if args.end >= 0:
            cfg.end = int(args.end)
    if args.max_samples and args.max_samples > 0:
        cfg.max_samples = int(args.max_samples)

    if args.debug:
        cfg.debug = True

    if args.do_sample:
        cfg.do_sample = True
    cfg.temperature = float(args.temperature)
    cfg.top_p = float(args.top_p)

    if args.bertscore_model.strip():
        cfg.bertscore_model = args.bertscore_model.strip()


# -----------------------------
# Main
# -----------------------------
def main():
    cfg = PipelineConfig()
    args = parse_args()
    apply_cli_overrides(cfg, args)
    print_cfg(cfg)

    banner("OPEN-QA TEST (RC + EF: reason-only + answer+reason; all + conditional; across-version std)")

    client = HFClient(
        model_name_or_path=cfg.model_path,
        max_new_tokens=cfg.max_new_tokens,
        do_sample=bool(cfg.do_sample),
        temperature=float(cfg.temperature),
        top_p=float(cfg.top_p),
        stop_words_list=list(cfg.stop_words or []),
    )

    per_version_per_q: List[List[Dict[str, Any]]] = []
    per_version_usage: Dict[str, Any] = {}
    meta_v1 = None

    run_versions = list(cfg.run_versions)


    for v in run_versions:
        path_v = cfg.qa_file.replace("version1", f"version{v}")
        if not os.path.exists(path_v):
            log(f"[openqa] file not found, skip: {path_v}", level="WARN")
            per_version_per_q.append([])
            per_version_usage[f"v{v}"] = {}
            continue

        meta, qas = load_openqa_jsonl(path_v, cfg=cfg)
        if meta_v1 is None:
            meta_v1 = meta

        if not qas:
            log(f"[openqa] no records in {path_v}, skip.", level="WARN")
            per_version_per_q.append([])
            per_version_usage[f"v{v}"] = {}
            continue

        banner(f"EVALUATING OPEN-QA FILE v{v} | #qas={len(qas)}")

        bert_model = (cfg.bertscore_model.strip() if cfg.bertscore_model else None)
        if bert_model:
            log(f"[openqa v{v}] Using BERTScore model: {bert_model}", level="INFO")

        recs, usage = evaluate_one_version_file(
            qas=qas,
            eval_version=v,
            client=client,
            batch_size=int(cfg.batch_size),
            max_repeat=int(cfg.max_repeat),
            debug=bool(cfg.debug),
            bertscore_model=bert_model,
            verbose=bool(cfg.verbose),
            log_every_batches=int(getattr(cfg, "log_every_batches", 1) or 1),
        )

        per_version_per_q.append(recs)
        per_version_usage[f"v{v}"] = usage

        # quick per-version logs
        n_total = len(recs)
        n_cov = sum(1 for r in recs if r.get("relation_coverage"))
        cov_acc = (n_cov / n_total) if n_total else 0.0

        rl_all = _mean([_getf(r, "rougeL_f1", 0.0) for r in recs])
        rl_ar_all = _mean([_getf(r, "rougeL_f1_answer_reason", 0.0) for r in recs])
        bs_all = _mean([_getf(r, "bertscore_f1", 0.0) for r in recs]) if bert_model else 0.0
        bs_ar_all = _mean([_getf(r, "bertscore_f1_answer_reason", 0.0) for r in recs]) if bert_model else 0.0

        log(f"[openqa v{v}] RC={cov_acc:.3f} ({n_cov}/{n_total})", level="INFO")
        log(f"[openqa v{v}] EF_reason ROUGE-L(all)={rl_all:.3f}", level="INFO")
        log(f"[openqa v{v}] EF_answer+reason ROUGE-L(all)={rl_ar_all:.3f}", level="INFO")
        if bert_model:
            log(f"[openqa v{v}] EF_reason BERTScore(all)={bs_all:.3f}", level="INFO")
            log(f"[openqa v{v}] EF_answer+reason BERTScore(all)={bs_ar_all:.3f}", level="INFO")

    run_summary = {
        "model_path": str(cfg.model_path),
        "max_new_tokens": int(cfg.max_new_tokens),
        "batch_size": int(cfg.batch_size),
        "max_repeat": int(cfg.max_repeat),
        "run_versions": list(map(int, run_versions)),
        "input_meta_v1": meta_v1,
        "per_version_usage": per_version_usage,
        "bertscore_model": (cfg.bertscore_model.strip() if cfg.bertscore_model else None),
        "range": {
            "start": cfg.start,
            "end": cfg.end,
            "run_idx": cfg.run_idx,
            "max_samples": cfg.max_samples,
        },
    }

    summary = save_openqa_reports(
        per_version_per_q=per_version_per_q,
        version_labels=run_versions,
        out_dir=cfg.out_dir,
        run_summary=run_summary,
    )

    banner("DONE")
    # overall quick prints
    av = summary.get("across_version", {})
    log(f"RC(all pooled)={summary.get('RC_all', 0.0):.3f}", level="INFO")
    log(
        f"RC(mean±std across versions)={av.get('RC_mean_across_versions', 0.0):.3f} ± "
        f"{av.get('RC_std_across_versions', 0.0):.3f}",
        level="INFO",
    )
    log(
        f"EF_reason ROUGE-L(all pooled)={summary.get('EF_reason_all_rougeL', 0.0):.3f} | "
        f"given_correct={summary.get('EF_reason_given_correct_rougeL', 0.0):.3f}",
        level="INFO",
    )
    log(
        f"EF_answer+reason ROUGE-L(all pooled)={summary.get('EF_answer_reason_all_rougeL', 0.0):.3f} | "
        f"given_correct={summary.get('EF_answer_reason_given_correct_rougeL', 0.0):.3f}",
        level="INFO",
    )
    if summary.get("run_summary", {}).get("bertscore_model"):
        log(
            f"EF_reason BERTScore(all pooled)={summary.get('EF_reason_all_bertscore', 0.0):.3f} | "
            f"given_correct={summary.get('EF_reason_given_correct_bertscore', 0.0):.3f}",
            level="INFO",
        )
        log(
            f"EF_answer+reason BERTScore(all pooled)={summary.get('EF_answer_reason_all_bertscore', 0.0):.3f} | "
            f"given_correct={summary.get('EF_answer_reason_given_correct_bertscore', 0.0):.3f}",
            level="INFO",
        )


if __name__ == "__main__":
    main()
