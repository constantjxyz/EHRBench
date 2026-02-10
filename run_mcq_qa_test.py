#!/usr/bin/env python3

import os
import json
import time
from typing import List, Dict, Any, Optional, Tuple, Iterable
from collections import defaultdict
import argparse

from config.mcq_qa_test_config import PipelineConfig
from llm.hf_client import HFClient
from prompting.runner import run_instruction_prompt
from prompting.prompts.eval_prompt import EVAL_MCQ_QA_INSTRUCTION, EXTRACT_MCQ_ANSWERS_INSTRUCTION, EVAL_MCQ_QA_THINKING_INSTRUCTION
from utils.common import banner, log, print_running_time
from utils.parse.extract_json import parse_json_with_key
from config.hf_model_path import get_model_path

from prompting.usage import new_usage, merge_usage
from utils.eval.eval_mcq_qa import EvalPerQuestion, save_test_reports


LETTERS = ["A", "B", "C", "D", "E", "F"]
START_TIME = time.time()
# import debugpy
# if os.environ.get("DEBUG", "0") == "1":
#     import debugpy
#     debugpy.listen(("0.0.0.0", 58370))
#     print("Waiting for debugger attach...")
#     debugpy.wait_for_client()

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
        
def _has_json_hint(raw: str) -> bool:
    s = (raw or "").lower()
    return ("```json" in s) or ('"answers"' in s) or ("answers" in s and "{" in s)

def _brackets_unbalanced(raw: str) -> bool:
    s = raw or ""
    return (s.count("{") > s.count("}")) or (s.count("[") > s.count("]"))

def _fence_unclosed(raw: str) -> bool:
    s = raw or ""
    return s.count("```") % 2 == 1

def _near_max_tokens(usage: Optional[Dict[str, Any]], max_new_tokens: int, margin: int = 8) -> bool:
    if not isinstance(usage, dict):
        return False
    ct = usage.get("completion_tokens", None)
    if ct is None:
        return False
    try:
        ct = int(ct)
    except Exception:
        return False
    return ct >= max(0, int(max_new_tokens) - int(margin))

def _classify_parse_failure(raw: str, usage: Optional[Dict[str, Any]], max_new_tokens: int) -> str:
    """
    Return a reason suffix for format errors:
    - truncated_no_json / truncated_json / json_malformed / schema_mismatch / no_json
    """
    raw = raw or ""
    hint = _has_json_hint(raw)
    truncated_like = _near_max_tokens(usage, max_new_tokens) or _brackets_unbalanced(raw) or _fence_unclosed(raw)

    any_json = parse_json_with_key(raw, key=None, max_tries=3)

    if truncated_like and not hint and any_json is None:
        return "truncated_no_json"   
    if truncated_like and (hint or any_json is not None):
        return "truncated_json"      
    if hint and any_json is None:
        return "json_malformed"     
    if isinstance(any_json, dict) and "answers" in any_json:
        return "schema_mismatch"     
    if not hint and any_json is None:
        return "no_json"             
    return "unknown"



# ----------------------------------------------------------------------
# IO: read meta + questions
# ----------------------------------------------------------------------
def load_jsonl_meta_and_questions(path: str, cfg: PipelineConfig) -> Tuple[Optional[Dict[str, Any]], List[Dict[str, Any]]]:
    meta = None
    qas: List[Dict[str, Any]] = []

    idx = 0  # counts only question records (same as your original load)
    with open(path, "r") as f:
        for line_no, line in enumerate(f, start=1):
            if not line.strip():
                continue
            obj = json.loads(line)

            rt = obj.get("record_type")
            if rt == "meta" and meta is None:
                meta = obj
                continue

            if rt != "question":
                continue

            if cfg.in_range(idx):
                # Use line number as stable fallback ids if missing
                if not obj.get("sample_id"):
                    obj["sample_id"] = f"{line_no}"
                if not obj.get("question_id"):
                    obj["question_id"] = f"{line_no}"
                if not (obj.get("base_question_id") or obj.get("base_qid")):
                    obj["base_question_id"] = f"{line_no}"
                qas.append(obj)
                if cfg.max_samples and len(qas) >= cfg.max_samples:
                    break
            idx += 1

    return meta, qas


def group_by_question_type(qas: List[Dict[str, Any]]) -> Dict[str, List[Dict[str, Any]]]:
    groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for q in qas:
        qt = str(q.get("question_type", "")).strip()
        if not qt:
            qt = "unknown"
        groups[qt].append(q)
    return groups


def n_choice_from_question_type(qtype: str) -> int:
    """
    "4choice" -> 4
    """
    s = str(qtype).strip().lower()
    if s.endswith("choice") and len(s) >= 6:
        try:
            return int(s[0])
        except Exception:
            pass
    # fallback: try parse leading digits
    digits = ""
    for ch in s:
        if ch.isdigit():
            digits += ch
        else:
            break
    if digits:
        return int(digits)
    raise ValueError(f"Cannot parse n_choice from question_type={qtype!r}")


# ----------------------------------------------------------------------
# Prompt construction
# ----------------------------------------------------------------------
def _safe_text(x: Any) -> str:
    if x is None:
        return ""
    return str(x)


def build_prompt(batch: List[Dict[str, Any]], n_choice: int) -> str:
    letters = LETTERS[:n_choice]
    blocks = []

    for i, q in enumerate(batch, start=1):
        lines = []
        lines.append(f"Question {i}:")
        lines.append(_safe_text(q.get("question", "")))

        for L in letters:
            lines.append(f"{L}. {_safe_text(q.get(f'choice_{L}', ''))}")

        blocks.append("\n".join(lines))

    return "\n\n".join(blocks) + "\n===================="


# ----------------------------------------------------------------------
# Parsing helper
# ----------------------------------------------------------------------
def _normalize_letter(x: Any) -> str:
    if not isinstance(x, str):
        return ""
    return x.strip().upper()


def parse_answers_letters(
    raw: str,
    expected_len: int,
    valid_letters: set,
    max_tries: int = 5,
) -> Optional[List[str]]:
    answers = parse_json_with_key(raw, key="answers", max_tries=max_tries)

    if isinstance(answers, list) and len(answers) == expected_len:
        answers2 = [_normalize_letter(a) for a in answers]
        if all(a in valid_letters for a in answers2):
            return answers2

    return None


# ----------------------------------------------------------------------
# Core evaluation (single version file, single question_type group)
# ----------------------------------------------------------------------
def evaluate_version_for_group(
    qas: List[Dict[str, Any]],
    eval_version: int,        # which version FILE we evaluated (v1/v2/...)
    cfg: PipelineConfig,
    client: HFClient,
    n_choice: int,
    extractor_client: Optional[HFClient] = None,
) -> Tuple[List[EvalPerQuestion], Dict[str, Any]]:
    valid_letters = set(LETTERS[:n_choice])
    usage_acc = new_usage()

    batches = [
        qas[i : i + cfg.qa_test_batch]
        for i in range(0, len(qas), cfg.qa_test_batch)
    ]

    start_time = time.time()
    per_question_results: List[EvalPerQuestion] = []

    total, correct = 0, 0
    for bidx, batch in enumerate(batches, start=1):
        batch_parse_failed = False
        if cfg.verbose and (bidx % (cfg.log_every_batches) == 0):
            elapsed = time.time() - start_time
            log(
                f"[v{eval_version}] Batch {bidx}/{len(batches)} | processed={total} | elapsed={elapsed:.1f}s",
                level="INFO",
            )

        prompt = build_prompt(batch, n_choice)

        preds: Optional[List[str]] = None
        last_raw = ""
        last_usage = None

        for attempt in range(1, cfg.max_repeat + 1):
            t0 = time.time()
            if cfg.thinking: 
                instruction = EVAL_MCQ_QA_THINKING_INSTRUCTION
            else:
                instruction = EVAL_MCQ_QA_INSTRUCTION
            try:
                out = run_instruction_prompt(
                    client,
                    instruction=instruction,
                    input_text=prompt,
                )
            except Exception as err:
                print(f"Exception confronted as {err} in batch {bidx}")
            call_elapsed = time.time() - t0

            raw = out.get("text", "")
            last_raw = raw

            usage = out.get("usage", None)
            last_usage = usage
            if isinstance(usage, dict):
                merge_usage(usage_acc, usage, elapsed_sec=call_elapsed)

            if cfg.debug or bidx <=3:
                print("=== INSTRUCTION ===")
                print(instruction)
                print("=== INPUT ===")
                print(prompt)
                print("=== OUTPUT ===")
                print(raw)

            parsed = parse_answers_letters(
                raw=raw,
                expected_len=len(batch),
                valid_letters=valid_letters,
                max_tries=5,
            )
            if parsed is not None:
                preds = parsed
                break

            if cfg.debug:
                log(f"[DEBUG][v{eval_version}] parse failed (attempt {attempt})", level="WARN")
                log(raw, level="DEBUG")
        # batch_parse_failed = False
        # if preds is None:
        #     batch_parse_failed = True
        #     preds = [""] * len(batch)
        
        batch_parse_failed = False
        batch_repaired = False
        if preds is None and extractor_client is not None:
            # Try extractor/repair once
            repair_input = (
                "====================\n"
                "RAW MODEL OUTPUT\n"
                "====================\n"
                f"{last_raw}\n"
            )
            t1 = time.time()
            out2 = run_instruction_prompt(
                extractor_client,
                instruction=EXTRACT_MCQ_ANSWERS_INSTRUCTION,
                input_text=repair_input,
            )
            call2_elapsed = time.time() - t1

            raw2 = out2.get("text", "")
            if cfg.debug:
                # print(EXTRACT_MCQ_ANSWERS_INSTRUCTION)
                # print(repair_input)
                log(f"[DEBUG][v{eval_version}] OUTPUT of REPAIR", level="WARN")
                log(raw2, level="DEBUG")
            # usage2 = out2.get("usage", None)
            # if isinstance(usage2, dict):
            #     merge_usage(extractor_usage_acc, usage2, elapsed_sec=call2_elapsed)

            parsed2 = parse_answers_letters(
                raw=raw2,
                expected_len=len(batch),
                valid_letters=valid_letters,
                max_tries=5,
            )
            if parsed2 is not None:
                preds = parsed2
                batch_repaired = True

        if preds is None:
            batch_parse_failed = True
            fail_reason = _classify_parse_failure(last_raw, last_usage, cfg.max_new_tokens)
            preds = [""] * len(batch)
            if cfg.debug:
                log(f"[DEBUG][v{eval_version}] giving up after {cfg.max_repeat} attempts", level="ERROR")
                # log(last_raw, level="DEBUG")

            if cfg.debug:
                log(f"[DEBUG][v{eval_version}] giving up after {cfg.max_repeat} attempts", level="ERROR")
                # log(last_raw, level="DEBUG")

        for q, pred in zip(batch, preds):
            total += 1

            gold = _normalize_letter(q.get("answer", ""))
            pred = _normalize_letter(pred)

            base_qid = q.get("base_question_id") or q.get("base_qid") or q.get("question_id", "")

            # IMPORTANT: your file uses "version" (int) in each question record.
            # We'll store it as paraphrase_version for compatibility with EvalPerQuestion schema.
            pv = q.get("version", q.get("paraphrase_version", 0))
            try:
                pv = int(pv)
            except Exception:
                pv = 0

            gold_text = _safe_text(q.get(f"choice_{gold}", "")) if gold else ""
            pred_text = _safe_text(q.get(f"choice_{pred}", "")) if pred else ""
            if batch_parse_failed:
                pred_choice_type = f"format_{fail_reason}"
                is_correct = False
                pred = ""
                pred_text = ""
            else:
                if pred not in valid_letters:
                    pred_choice_type = "format_invalid_letter"
                    is_correct = False
                else:
                    is_correct = (pred == gold)
                    if is_correct:
                        pred_choice_type = "correct"
                    else:
                        pred_choice_type = (q.get(f"choice_{pred}_type", None) or "unknown")
                        pred_choice_type = str(pred_choice_type).lower()

                if batch_repaired:
                    # Mark that this batch was repaired by extractor
                    pred_choice_type = f"repaired_{pred_choice_type}"

            if is_correct:
                correct += 1

            per_question_results.append(
                EvalPerQuestion(
                    sample_id=str(q.get("sample_id", "")),
                    question_id=str(q.get("question_id", "")),
                    base_question_id=str(base_qid),
                    paraphrase_version=pv,
                    eval_version=int(eval_version),
                    gold=gold,
                    pred=pred if pred in valid_letters else "",
                    correct=bool(is_correct),
                    pred_text=str(pred_text),
                    gold_text=str(gold_text),
                    pred_choice_type=str(pred_choice_type),
                )
            )

        if cfg.verbose and (bidx % (cfg.log_every_batches) == 0):
            acc = correct / total if total else 0.0
            log(f"[v{eval_version}] running accuracy={acc:.3f} ({correct}/{total})", level="INFO")

    return per_question_results, usage_acc

# ----------------------------------------------------------------------
# CLI overrides
# ----------------------------------------------------------------------
def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="MCQ QA evaluation (multi-version) with CLI overrides",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Common overrides you asked for
    p.add_argument("--task", type=str, default=None, choices=["prognosis", "diagnosis", "treatment", "treatment"])
    p.add_argument("--model_name", type=str, default=None,)
    p.add_argument("--model_path", type=str, default=None, help="Override model_path directly (higher priority than --model_name).")
    p.add_argument("--qa_file", type=str, default=None,
                   help='Path to version1.jsonl (used as base; other versions resolved by replacing "version1").')

    p.add_argument("--result_dir", type=str, default='./', help="Root result dir (cfg.result_dir).")
    p.add_argument("--prefix", type=str, default='try', help="Output subdir prefix (cfg.prefix).")

    # Optional but often handy
    p.add_argument("--choice_type", type=str, default="4choice", choices=["4choice", "5choice", "6choice"],
                   help="If set, only evaluate this question_type; if None, infer/run all in file.")
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--end", type=int, default=10)
    p.add_argument("--max_samples", type=int, default=None)

    p.add_argument("--qa_test_batch", type=int, default=None)
    p.add_argument("--max_repeat", type=int, default=None)

    p.add_argument("--max_new_tokens", type=int, default=128)
    p.add_argument("--do_sample", action="store_true", help="Enable sampling (sets do_sample=True).")
    p.add_argument("--temperature", type=float, default=None)
    p.add_argument("--top_p", type=float, default=None)
    
    p.add_argument("--debug", action="store_true", help="Enable debug mode (sets cfg.debug=True).")
    p.add_argument("--quiet", action="store_true", help="Disable verbose logging (sets cfg.verbose=False).")
    p.add_argument("--thinking", action="store_true", help="Enabling thinking")
    p.add_argument("--all_version", action="store_true", help="Run all verion files")
    p.add_argument("--all_question", action="store_true", help="Run all questions")
    return p


def apply_cli_overrides(cfg: PipelineConfig, args: argparse.Namespace) -> PipelineConfig:
    # task
    if args.task is not None:
        cfg.task = args.task

    # range / sampling
    if args.start is not None:
        cfg.start = int(args.start)
    if args.end is not None:
        cfg.end = int(args.end)
    if args.max_samples is not None:
        cfg.max_samples = int(args.max_samples)

    # choice type
    if args.choice_type is not None:
        cfg.choice_type = args.choice_type

    # files/dirs/prefix
    if args.qa_file is not None:
        cfg.qa_file = args.qa_file
        # 强烈建议保证 resolve_qa_file() 可用
        if "version1" not in cfg.qa_file:
            log(f"[WARN] --qa_file does not contain 'version1'. resolve_qa_file() may not work: {cfg.qa_file}", level="WARN")

    if args.result_dir is not None:
        cfg.result_dir = args.result_dir
    if args.prefix is not None:
        cfg.prefix = args.prefix

    # model override (priority: model_path > model_name)
    if args.model_path is not None:
        cfg.model_path = args.model_path
    elif args.model_name is not None:
        cfg.model_path = get_model_path(args.model_name)

    # decoding
    if args.max_new_tokens is not None:
        cfg.max_new_tokens = int(args.max_new_tokens)
    if args.do_sample:
        cfg.do_sample = True
    if args.temperature is not None:
        cfg.temperature = float(args.temperature)
    if args.top_p is not None:
        cfg.top_p = float(args.top_p)

    # eval behavior
    if args.qa_test_batch is not None:
        cfg.qa_test_batch = int(args.qa_test_batch)
    if args.max_repeat is not None:
        cfg.max_repeat = int(args.max_repeat)

    # logging
    if args.debug:
        cfg.debug = True
    if args.quiet:
        cfg.verbose = False

    if args.thinking:
        cfg.thinking = True
        cfg.max_new_tokens = 8192
        cfg.run_version = [1]
        cfg.format_polishing = True
        # cfg.stop_words = [] 
    if args.all_version:
        cfg.run_version = [1,2,3,4,5,6]
    if args.all_question:
        cfg.start = 0
        cfg.end = None
    return cfg


# ----------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------
def main():
    banner("MCQ QA EVALUATION (RICH METRICS, MIXED QUESTION_TYPES OK)")
    parser = build_arg_parser()
    args = parser.parse_args()
    cfg = PipelineConfig()
    cfg = apply_cli_overrides(cfg, args)
    print_cfg(cfg)

    client = HFClient(
        model_name_or_path=cfg.model_path,
        max_new_tokens=cfg.max_new_tokens,
        do_sample=cfg.do_sample,
        temperature=cfg.temperature,
        top_p=cfg.top_p,
        stop_words_list=cfg.stop_words,
    )

    if cfg.format_polishing:
        extractor_client = HFClient(
            model_name_or_path="PATH",
            max_new_tokens=100,
            do_sample=False,
            temperature=0.0,
            top_p=1.0,
            stop_words_list=[],
        )
        log(f"Extractor model: PATH", level="INFO")
    else:
        extractor_client = None

    

    # Load v1 as the reference for available question_types (+ meta)
    meta_v1, qas_v1 = load_jsonl_meta_and_questions(cfg.resolve_qa_file(1), cfg)
    if not qas_v1:
        raise ValueError(f"No question records found in {cfg.resolve_qa_file(1)}")

    groups_v1 = group_by_question_type(qas_v1)

    # Decide which question_types to run
    # - if cfg.choice_type specified: only that
    # - else: run all in file (e.g., 4choice/5choice/6choice)
    if cfg.choice_type is not None:
        wanted = str(cfg.choice_type)
        if wanted not in groups_v1:
            raise ValueError(f"cfg.choice_type={wanted} not found in v1 file. Found types={sorted(groups_v1.keys())}")
        types_to_run = [wanted]
    else:
        # run all known types except "unknown"
        types_to_run = [t for t in sorted(groups_v1.keys()) if t != "unknown"]

    log(f"Found question_types in v1: {sorted(groups_v1.keys())}", level="INFO")
    log(f"Will evaluate question_types: {types_to_run}", level="INFO")

    # Evaluate each question_type into its own subdir
    overall_out_root = cfg.output_root()
    os.makedirs(overall_out_root, exist_ok=True)

    for qtype in types_to_run:
        n_choice = n_choice_from_question_type(qtype)

        # only evaluate versions <= n_choice (your original logic)
        run_versions = [v for v in cfg.run_version if v <= n_choice]
        if not run_versions:
            log(f"Skip {qtype}: cfg.run_version has no versions <= {n_choice}", level="WARN")
            continue

        banner(f"EVALUATING GROUP: {qtype} (n_choice={n_choice})")

        t_all = time.time()
        per_version_per_q: List[List[EvalPerQuestion]] = []
        per_version_usage: Dict[str, Any] = {}
        total_usage = new_usage()

        # load each version file, filter by question_type, then evaluate
        for v in run_versions:
            qa_path = cfg.resolve_qa_file(v)
            meta_v, qas_v = load_jsonl_meta_and_questions(qa_path, cfg)
            groups_v = group_by_question_type(qas_v)
            qas_group = groups_v.get(qtype, [])

            if not qas_group:
                log(f"[{qtype}] v{v}: no questions found, skip.", level="WARN")
                per_version_per_q.append([])
                per_version_usage[f"v{v}"] = new_usage()
                continue

            banner(f"[{qtype}] VERSION FILE v{v} | #qas={len(qas_group)}")

            per_q_results, usage_v = evaluate_version_for_group(
                qas=qas_group,
                eval_version=v,
                cfg=cfg,
                client=client,
                n_choice=n_choice,
                extractor_client=extractor_client,
            )

            per_version_per_q.append(per_q_results)
            per_version_usage[f"v{v}"] = usage_v
            merge_usage(total_usage, usage_v)

            n_total = len(per_q_results)
            n_correct = sum(1 for r in per_q_results if r.correct)
            acc = (n_correct / n_total) if n_total else 0.0
            log(f"[{qtype}][v{v}] accuracy={acc:.3f} ({n_correct}/{n_total})", level="INFO")

        # run_summary: include both evaluation config and input meta (if present)
        total_wall = time.time() - t_all
        run_summary = {
            "wall_time_sec": float(total_wall),
            "version_labels": list(map(int, run_versions)),
            "model_name_or_path": str(cfg.model_path),
            "max_new_tokens":int(cfg.max_new_tokens),
            "qa_test_batch": int(cfg.qa_test_batch),
            "max_repeat": int(cfg.max_repeat),
            "question_type": str(qtype),
            "n_choice": int(n_choice),
            "total_usage": total_usage,
            "per_version_usage": per_version_usage,
            "input_meta_v1": meta_v1,  # <-- your jsonl meta line goes here
        }

        # write outputs to subdir per qtype
        out_dir = os.path.join(overall_out_root)
        summary = save_test_reports(
            per_version_per_q=per_version_per_q,
            version_labels=run_versions,
            out_dir=out_dir,
            run_summary=run_summary,
        )

        banner(f"[{qtype}] SUMMARY (KEY)")
        log(f"#base_questions={summary.get('n_base_questions')}, #versions={summary.get('n_versions')}", level="INFO")
        log(f"total_predictions={summary.get('total_predictions')}", level="INFO")
        log(f"total_correct={summary.get('total_correct')}, total_wrong={summary.get('total_wrong')}", level="INFO")
        log(
            f"acc(base) mean±std: {summary.get('accuracy_mean_across_base_questions', 0.0):.3f} ± "
            f"{summary.get('accuracy_std_across_base_questions', 0.0):.3f}",
            level="INFO",
        )
        log(
            f"consistency(choice) mean±std: {summary.get('consistency_mean_across_base_questions', 0.0):.3f} ± "
            f"{summary.get('consistency_std_across_base_questions', 0.0):.3f}",
            level="INFO",
        )
    
    banner("DONE")


if __name__ == "__main__":
    main()
    print_running_time(START_TIME)
