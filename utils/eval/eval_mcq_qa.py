# utils/eval.py
import os
import json
import csv
import numpy as np
from collections import Counter
from typing import Dict, List, Tuple, Any
from dataclasses import dataclass
from pydantic import BaseModel


@dataclass
class VersionEvalResult:
    n_qa: int
    n_correct: int
    correct_qids: List[str]
    wrong_qids: List[str]
    overall_accuracy: float
    error_counter: Counter  # includes "correct" + wrong types (+ optionally "format")


class EvalPerQuestion(BaseModel):
    sample_id: str
    question_id: str
    base_question_id: str
    paraphrase_version: int
    eval_version: int  # which QA file version we evaluated
    gold: str
    pred: str
    correct: bool
    pred_text: str = ""
    gold_text: str = ""
    pred_choice_type: str


def _sort_key_maybe_int(z: str):
    return int(z) if str(z).isdigit() else str(z)


def compute_flip_matrix_from_correctness(correct_mat: np.ndarray) -> np.ndarray:
    V = correct_mat.shape[0]
    flip = np.zeros((V, V), dtype=float)
    for i in range(V):
        for j in range(V):
            flip[i, j] = float(np.mean(correct_mat[i] != correct_mat[j]))
    return flip


def save_test_reports(
    per_version_per_q: List[List[EvalPerQuestion]],
    version_labels: List[int],
    out_dir: str,
    run_summary: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    """
    Write 3 files:
      - question_result.csv  (per base_question_id)
      - summary.json         (merge-friendly)
      - detail.jsonl         (streaming, huge)

    detail.jsonl format:
      line1: {"_type":"meta","run_summary":...,"version_labels":[...]}
      line2+: {"_type":"pred", ...EvalPerQuestion fields...}
    """
    if len(per_version_per_q) != len(version_labels):
        raise ValueError("per_version_per_q and version_labels length mismatch.")

    os.makedirs(out_dir, exist_ok=True)
    V = len(version_labels)

    # -------- collect base ids + meta --------
    meta: Dict[str, Dict[str, Any]] = {}
    all_base = set()
    for per_q in per_version_per_q:
        for r in per_q:
            base = str(r.base_question_id)
            all_base.add(base)
            if base not in meta:
                meta[base] = {
                    "base_question_id": base,
                }

    base_qids = sorted(all_base, key=_sort_key_maybe_int)
    Q = len(base_qids)
    idx = {b: i for i, b in enumerate(base_qids)}

    # correctness matrix (V x Q)
    correct_mat = np.zeros((V, Q), dtype=int)

    # for lookup: (vlabel, base) -> EvalPerQuestion
    per_map: Dict[Tuple[int, str], EvalPerQuestion] = {}
    for v_idx, vlabel in enumerate(version_labels):
        for r in per_version_per_q[v_idx]:
            b = str(r.base_question_id)
            per_map[(vlabel, b)] = r
            j = idx[b]
            correct_mat[v_idx, j] = 1 if r.correct else 0

    # -------- question_result.csv rows (per base) --------
    rows: List[Dict[str, Any]] = []
    base_acc: List[float] = []
    base_consistency: List[float] = []

    prediction_type_counter_all = Counter()   # over ALL predictions
    prediction_type_counter_wrong = Counter() # over WRONG predictions

    for base in base_qids:
        j = idx[base]
        acc = float(np.mean(correct_mat[:, j])) if V else 0.0

        preds_text: List[str] = []
        type_seq: List[str] = []
        correct_versions, wrong_versions = [], []

        for vlabel in version_labels:
            vkey = f"v{vlabel}"
            r = per_map.get((vlabel, base), None)

            if r is None:
                pred_text = ""
                ptype = "format"
                is_corr = False
            else:
                pred_text = (r.pred_text or "").strip()
                ptype = (r.pred_choice_type or ("correct" if r.correct else "unknown")).lower()
                is_corr = bool(r.correct)

            preds_text.append(pred_text)
            type_seq.append(f"{vkey}:{ptype}")

            prediction_type_counter_all[ptype] += 1
            if not is_corr:
                prediction_type_counter_wrong[ptype] += 1

            if is_corr:
                correct_versions.append(vkey)
            else:
                wrong_versions.append(vkey)

        # consistency over ANSWER STRING across versions (shuffling-safe)
        # treat "" as a valid bucket (all-empty => consistency=1)
        c = Counter(preds_text)
        majority_cnt = max(c.values()) if c else 0
        consistency = float(majority_cnt / V) if V else 0.0

        rows.append(
            {
                "base_question_id": base,
                "acc": acc,
                "consistency": consistency,
                "correct_versions": ";".join(correct_versions),
                "wrong_versions": ";".join(wrong_versions),
                "prediction_types": ";".join(type_seq),
            }
        )

        base_acc.append(acc)
        base_consistency.append(consistency)

    # -------- per-version summary counts --------
    version_summary = []
    per_version_acc = []
    total_predictions = V * Q
    total_correct = int(np.sum(correct_mat))
    total_wrong = int(total_predictions - total_correct)

    for v_idx, vlabel in enumerate(version_labels):
        n_total = Q
        n_correct = int(np.sum(correct_mat[v_idx])) if Q else 0
        n_wrong = int(n_total - n_correct)
        acc_v = float(n_correct / n_total) if n_total else 0.0
        per_version_acc.append(acc_v)
        version_summary.append(
            {
                "version": int(vlabel),
                "n_total": int(n_total),
                "n_correct": int(n_correct),
                "n_wrong": int(n_wrong),
                "accuracy": float(acc_v),
            }
        )

    # flip matrix
    flip = compute_flip_matrix_from_correctness(correct_mat)

    # -------- summary (merge-friendly) --------
    def _sum(xs): return float(np.sum(xs)) if xs else 0.0
    def _sumsq(xs): return float(np.sum(np.array(xs, dtype=float) ** 2)) if xs else 0.0
    def _mean(xs): return float(np.mean(xs)) if xs else 0.0
    def _std(xs): return float(np.std(xs)) if xs else 0.0

    summary = {
        "run_summary": run_summary,

        "n_versions": int(V),
        "version_labels": list(map(int, version_labels)),
        "n_base_questions": int(Q),

        "total_predictions": int(total_predictions),
        "total_correct": int(total_correct),
        "total_wrong": int(total_wrong),

        "version_summary": version_summary,
        "accuracy_mean_across_versions": _mean(per_version_acc),
        "accuracy_std_across_versions": _std(per_version_acc),

        # NOTE: keep these as float (DO NOT cast to int)
        "base_acc_sum": _sum(base_acc),
        "base_acc_sumsq": _sumsq(base_acc),
        "base_consistency_sum": _sum(base_consistency),
        "base_consistency_sumsq": _sumsq(base_consistency),

        "accuracy_mean_across_base_questions": _mean(base_acc),
        "accuracy_std_across_base_questions": _std(base_acc),
        "consistency_mean_across_base_questions": _mean(base_consistency),
        "consistency_std_across_base_questions": _std(base_consistency),

        "prediction_type_counter_all": dict(prediction_type_counter_all),
        "prediction_type_counter_wrong": dict(prediction_type_counter_wrong),

        "flip_matrix": flip.tolist(),
    }

    # -------- write files --------
    csv_path = os.path.join(out_dir, "question_result.csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "base_question_id",
            "acc",
            "consistency",
            "correct_versions",
            "wrong_versions",
            "prediction_types",
        ])
        for r in rows:
            w.writerow([
                r["base_question_id"],
                f"{float(r['acc']):.3f}",
                f"{float(r['consistency']):.3f}",
                r.get("correct_versions", ""),
                r.get("wrong_versions", ""),
                r.get("prediction_types", ""),
            ])

    summary_path = os.path.join(out_dir, "summary.json")
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)

    # NEW: detail.jsonl (streaming)
    detail_path = os.path.join(out_dir, "detail.jsonl")
    with open(detail_path, "w") as f:
        # meta header line
        f.write(json.dumps({
            "_type": "meta",
            "run_summary": run_summary,
            "version_labels": list(map(int, version_labels)),
        }) + "\n")

        # prediction lines
        for per_q in per_version_per_q:
            for r in per_q:
                f.write(json.dumps({
                    "_type": "pred",
                    **r.model_dump(),
                }) + "\n")

    print(f"Saved question_result.csv: {csv_path}")
    print(f"Saved summary.json      : {summary_path}")
    print(f"Saved detail.jsonl      : {detail_path}")
    return summary
