from typing import List, Dict, Any, Optional, Tuple
from collections import defaultdict, Counter
import os
import json
import csv

# -----------------------------
# Text utils
# -----------------------------
def _s(x: Any) -> str:
    return "" if x is None else str(x)


def _strip(x: Any) -> str:
    return _s(x).strip()


def _tok(s: str) -> List[str]:
    return [t for t in _strip(s).lower().split() if t]


# -----------------------------
# Simple stats (no numpy dep)
# -----------------------------
def _mean(xs: List[float]) -> float:
    return float(sum(xs) / len(xs)) if xs else 0.0


def _std(xs: List[float]) -> float:
    if len(xs) <= 1:
        return 0.0
    m = _mean(xs)
    var = sum((x - m) ** 2 for x in xs) / len(xs)
    return float(var ** 0.5)


def _getf(rec: Dict[str, Any], key: str, default: float = 0.0) -> float:
    try:
        v = rec.get(key, default)
        return float(v) if v is not None else float(default)
    except Exception:
        return float(default)
    

# -----------------------------
# ROUGE helpers (no external deps)
# -----------------------------
def _lcs_len(a: List[str], b: List[str]) -> int:
    n, m = len(a), len(b)
    if n == 0 or m == 0:
        return 0
    dp = [0] * (m + 1)
    for i in range(1, n + 1):
        prev = 0
        ai = a[i - 1]
        for j in range(1, m + 1):
            tmp = dp[j]
            if ai == b[j - 1]:
                dp[j] = prev + 1
            else:
                if dp[j] < dp[j - 1]:
                    dp[j] = dp[j - 1]
            prev = tmp
    return dp[m]


def rouge_l_f1(pred: str, gold: str) -> float:
    p = _tok(pred)
    g = _tok(gold)
    if not p and not g:
        return 1.0
    if not p or not g:
        return 0.0
    lcs = _lcs_len(p, g)
    prec = lcs / len(p) if p else 0.0
    rec = lcs / len(g) if g else 0.0
    if prec + rec == 0:
        return 0.0
    return 2 * prec * rec / (prec + rec)


def rouge_1_f1(pred: str, gold: str) -> float:
    p = _tok(pred)
    g = _tok(gold)
    if not p and not g:
        return 1.0
    if not p or not g:
        return 0.0
    cp = Counter(p)
    cg = Counter(g)
    overlap = 0
    for t, c in cp.items():
        overlap += min(c, cg.get(t, 0))
    prec = overlap / len(p) if p else 0.0
    rec = overlap / len(g) if g else 0.0
    if prec + rec == 0:
        return 0.0
    return 2 * prec * rec / (prec + rec)


# -----------------------------
# BERTScore (required if bertscore_model set)
# -----------------------------
def bertscore_f1_required(
    preds: List[str],
    golds: List[str],
    model_type: str,
) -> List[float]:
    """
    REQUIRED: compute BERTScore F1 per example.

    Supports arbitrary HF model names by auto-setting num_layers when bert_score
    does not recognize model_type in its internal model2layers mapping.

    NOTE:
    - This will download model weights from HuggingFace the first time (cache afterwards).
    - If you run on a cluster without internet, pre-download/cache or point to a local path.
    """
    try:
        from bert_score import score as bert_score  # type: ignore
    except Exception as e:
        raise RuntimeError(
            "BERTScore is required but bert_score is not installed. "
            "Install: pip install bert-score"
        ) from e

    # 1) standard path
    try:
        P, R, F1 = bert_score(
            preds,
            golds,
            model_type=model_type,
            lang="en",
            rescale_with_baseline=True,
        )
        return [float(x) for x in F1.tolist()]
    except KeyError:
        # 2) fallback: provide num_layers
        m = (model_type or "").lower()
        if "xlarge" in m:
            num_layers = 48
        elif "large" in m:
            num_layers = 24
        else:
            num_layers = 12

        P, R, F1 = bert_score(
            preds,
            golds,
            model_type=model_type,
            num_layers=num_layers,
            lang="en",
            rescale_with_baseline=True,
        )
        return [float(x) for x in F1.tolist()]
    
    
# -----------------------------
# Metrics aggregation helpers
# -----------------------------
def _metrics_from_recs(recs: List[Dict[str, Any]]) -> Dict[str, float]:
    cov = [1.0 if r.get("relation_coverage") else 0.0 for r in recs]
    out = {
        "n": float(len(recs)),
        "RC": _mean(cov),

        # reason-only
        "EF_r_rouge1": _mean([_getf(r, "rouge1_f1", 0.0) for r in recs]),
        "EF_r_rougeL": _mean([_getf(r, "rougeL_f1", 0.0) for r in recs]),
        "EF_r_bertscore": _mean([_getf(r, "bertscore_f1", 0.0) for r in recs]),

        # answer+reason
        "EF_ar_rouge1": _mean([_getf(r, "rouge1_f1_answer_reason", 0.0) for r in recs]),
        "EF_ar_rougeL": _mean([_getf(r, "rougeL_f1_answer_reason", 0.0) for r in recs]),
        "EF_ar_bertscore": _mean([_getf(r, "bertscore_f1_answer_reason", 0.0) for r in recs]),
    }
    return out


def _across_version_mean_std(
    per_version_recs: List[List[Dict[str, Any]]],
    version_labels: List[int],
) -> Dict[str, Any]:
    """
    Compute per-version metrics, then mean/std across versions.
    Also compute conditional (given_correct) per-version metrics.
    """
    assert len(per_version_recs) == len(version_labels)

    per_v = []
    for vlabel, recs in zip(version_labels, per_version_recs):
        m_all = _metrics_from_recs(recs)
        recs_c = [r for r in recs if bool(r.get("relation_coverage"))]
        m_c = _metrics_from_recs(recs_c)

        per_v.append({
            "version": int(vlabel),
            "n": int(len(recs)),
            "n_given_correct": int(len(recs_c)),

            # all
            "RC": float(m_all["RC"]),
            "EF_r_rouge1_all": float(m_all["EF_r_rouge1"]),
            "EF_r_rougeL_all": float(m_all["EF_r_rougeL"]),
            "EF_r_bertscore_all": float(m_all["EF_r_bertscore"]),
            "EF_ar_rouge1_all": float(m_all["EF_ar_rouge1"]),
            "EF_ar_rougeL_all": float(m_all["EF_ar_rougeL"]),
            "EF_ar_bertscore_all": float(m_all["EF_ar_bertscore"]),

            # conditional
            "EF_r_rouge1_given_correct": float(m_c["EF_r_rouge1"]),
            "EF_r_rougeL_given_correct": float(m_c["EF_r_rougeL"]),
            "EF_r_bertscore_given_correct": float(m_c["EF_r_bertscore"]),
            "EF_ar_rouge1_given_correct": float(m_c["EF_ar_rouge1"]),
            "EF_ar_rougeL_given_correct": float(m_c["EF_ar_rougeL"]),
            "EF_ar_bertscore_given_correct": float(m_c["EF_ar_bertscore"]),
        })

    # collect arrays for mean/std
    def col(k: str) -> List[float]:
        return [float(x.get(k, 0.0) or 0.0) for x in per_v]

    summary = {
        "RC_mean_across_versions": _mean(col("RC")),
        "RC_std_across_versions": _std(col("RC")),

        # reason-only all
        "EF_r_rouge1_all_mean_across_versions": _mean(col("EF_r_rouge1_all")),
        "EF_r_rouge1_all_std_across_versions": _std(col("EF_r_rouge1_all")),
        "EF_r_rougeL_all_mean_across_versions": _mean(col("EF_r_rougeL_all")),
        "EF_r_rougeL_all_std_across_versions": _std(col("EF_r_rougeL_all")),
        "EF_r_bertscore_all_mean_across_versions": _mean(col("EF_r_bertscore_all")),
        "EF_r_bertscore_all_std_across_versions": _std(col("EF_r_bertscore_all")),

        # reason-only conditional
        "EF_r_rouge1_given_correct_mean_across_versions": _mean(col("EF_r_rouge1_given_correct")),
        "EF_r_rouge1_given_correct_std_across_versions": _std(col("EF_r_rouge1_given_correct")),
        "EF_r_rougeL_given_correct_mean_across_versions": _mean(col("EF_r_rougeL_given_correct")),
        "EF_r_rougeL_given_correct_std_across_versions": _std(col("EF_r_rougeL_given_correct")),
        "EF_r_bertscore_given_correct_mean_across_versions": _mean(col("EF_r_bertscore_given_correct")),
        "EF_r_bertscore_given_correct_std_across_versions": _std(col("EF_r_bertscore_given_correct")),

        # answer+reason all
        "EF_ar_rouge1_all_mean_across_versions": _mean(col("EF_ar_rouge1_all")),
        "EF_ar_rouge1_all_std_across_versions": _std(col("EF_ar_rouge1_all")),
        "EF_ar_rougeL_all_mean_across_versions": _mean(col("EF_ar_rougeL_all")),
        "EF_ar_rougeL_all_std_across_versions": _std(col("EF_ar_rougeL_all")),
        "EF_ar_bertscore_all_mean_across_versions": _mean(col("EF_ar_bertscore_all")),
        "EF_ar_bertscore_all_std_across_versions": _std(col("EF_ar_bertscore_all")),

        # answer+reason conditional
        "EF_ar_rouge1_given_correct_mean_across_versions": _mean(col("EF_ar_rouge1_given_correct")),
        "EF_ar_rouge1_given_correct_std_across_versions": _std(col("EF_ar_rouge1_given_correct")),
        "EF_ar_rougeL_given_correct_mean_across_versions": _mean(col("EF_ar_rougeL_given_correct")),
        "EF_ar_rougeL_given_correct_std_across_versions": _std(col("EF_ar_rougeL_given_correct")),
        "EF_ar_bertscore_given_correct_mean_across_versions": _mean(col("EF_ar_bertscore_given_correct")),
        "EF_ar_bertscore_given_correct_std_across_versions": _std(col("EF_ar_bertscore_given_correct")),
    }

    return {"per_version": per_v, "across_version": summary}

# -----------------------------
# Reports
# -----------------------------
def save_openqa_reports(
    per_version_per_q: List[List[Dict[str, Any]]],
    version_labels: List[int],
    out_dir: str,
    run_summary: Optional[Dict[str, Any]] = None,
):
    os.makedirs(out_dir, exist_ok=True)

    all_recs = [r for block in per_version_per_q for r in block]
    all_correct = [r for r in all_recs if bool(r.get("relation_coverage"))]

    m_all = _metrics_from_recs(all_recs)
    m_c = _metrics_from_recs(all_correct)

    across = _across_version_mean_std(per_version_per_q, version_labels)
    per_version_rows = across["per_version"]
    across_version_summary = across["across_version"]

    summary = {
        "run_summary": run_summary,
        "version_labels": list(map(int, version_labels)),
        "n_versions": int(len(version_labels)),
        "n_questions_total": int(len(all_recs)),
        "n_questions_given_correct": int(len(all_correct)),

        # overall (pool all questions)
        "RC_all": float(m_all["RC"]),

        "EF_reason_all_rouge1": float(m_all["EF_r_rouge1"]),
        "EF_reason_all_rougeL": float(m_all["EF_r_rougeL"]),
        "EF_reason_all_bertscore": float(m_all["EF_r_bertscore"]),

        "EF_reason_given_correct_rouge1": float(m_c["EF_r_rouge1"]),
        "EF_reason_given_correct_rougeL": float(m_c["EF_r_rougeL"]),
        "EF_reason_given_correct_bertscore": float(m_c["EF_r_bertscore"]),

        "EF_answer_reason_all_rouge1": float(m_all["EF_ar_rouge1"]),
        "EF_answer_reason_all_rougeL": float(m_all["EF_ar_rougeL"]),
        "EF_answer_reason_all_bertscore": float(m_all["EF_ar_bertscore"]),

        "EF_answer_reason_given_correct_rouge1": float(m_c["EF_ar_rouge1"]),
        "EF_answer_reason_given_correct_rougeL": float(m_c["EF_ar_rougeL"]),
        "EF_answer_reason_given_correct_bertscore": float(m_c["EF_ar_bertscore"]),

        # across-version mean/std
        "across_version": across_version_summary,

        # optional: include per-version table in json too
        "per_version": per_version_rows,
    }

    # 1) version_summary.csv
    ver_csv = os.path.join(out_dir, "version_summary.csv")
    with open(ver_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "version",
            "n",
            "n_given_correct",
            "RC",

            "EF_r_rouge1_all",
            "EF_r_rougeL_all",
            "EF_r_bertscore_all",
            "EF_r_rouge1_given_correct",
            "EF_r_rougeL_given_correct",
            "EF_r_bertscore_given_correct",

            "EF_ar_rouge1_all",
            "EF_ar_rougeL_all",
            "EF_ar_bertscore_all",
            "EF_ar_rouge1_given_correct",
            "EF_ar_rougeL_given_correct",
            "EF_ar_bertscore_given_correct",
        ])
        for r in per_version_rows:
            w.writerow([
                r["version"],
                r["n"],
                r["n_given_correct"],
                f"{r['RC']:.6f}",

                f"{r['EF_r_rouge1_all']:.6f}",
                f"{r['EF_r_rougeL_all']:.6f}",
                f"{r['EF_r_bertscore_all']:.6f}",
                f"{r['EF_r_rouge1_given_correct']:.6f}",
                f"{r['EF_r_rougeL_given_correct']:.6f}",
                f"{r['EF_r_bertscore_given_correct']:.6f}",

                f"{r['EF_ar_rouge1_all']:.6f}",
                f"{r['EF_ar_rougeL_all']:.6f}",
                f"{r['EF_ar_bertscore_all']:.6f}",
                f"{r['EF_ar_rouge1_given_correct']:.6f}",
                f"{r['EF_ar_rougeL_given_correct']:.6f}",
                f"{r['EF_ar_bertscore_given_correct']:.6f}",
            ])

    # 2) per base_question_id aggregates
    by_base: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in all_recs:
        by_base[str(r.get("base_question_id", ""))].append(r)

    base_csv = os.path.join(out_dir, "question_result.csv")
    with open(base_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "base_question_id",
            "n_records",
            "n_given_correct",
            "RC",

            # reason-only
            "EF_r_rouge1_all",
            "EF_r_rougeL_all",
            "EF_r_bertscore_all",
            "EF_r_rouge1_given_correct",
            "EF_r_rougeL_given_correct",
            "EF_r_bertscore_given_correct",

            # answer+reason
            "EF_ar_rouge1_all",
            "EF_ar_rougeL_all",
            "EF_ar_bertscore_all",
            "EF_ar_rouge1_given_correct",
            "EF_ar_rougeL_given_correct",
            "EF_ar_bertscore_given_correct",
        ])

        for base in sorted(by_base.keys()):
            xs = by_base[base]
            xs_c = [r for r in xs if bool(r.get("relation_coverage"))]
            m_b = _metrics_from_recs(xs)
            m_bc = _metrics_from_recs(xs_c)

            w.writerow([
                base,
                int(len(xs)),
                int(len(xs_c)),
                f"{m_b['RC']:.6f}",

                f"{m_b['EF_r_rouge1']:.6f}",
                f"{m_b['EF_r_rougeL']:.6f}",
                f"{m_b['EF_r_bertscore']:.6f}",
                f"{m_bc['EF_r_rouge1']:.6f}",
                f"{m_bc['EF_r_rougeL']:.6f}",
                f"{m_bc['EF_r_bertscore']:.6f}",

                f"{m_b['EF_ar_rouge1']:.6f}",
                f"{m_b['EF_ar_rougeL']:.6f}",
                f"{m_b['EF_ar_bertscore']:.6f}",
                f"{m_bc['EF_ar_rouge1']:.6f}",
                f"{m_bc['EF_ar_rougeL']:.6f}",
                f"{m_bc['EF_ar_bertscore']:.6f}",
            ])

    # 3) summary.json
    summary_path = os.path.join(out_dir, "summary.json")
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)

    # 4) detail.jsonl (streaming)
    detail_path = os.path.join(out_dir, "detail.jsonl")
    with open(detail_path, "w") as f:
        f.write(json.dumps({
            "_type": "meta",
            "run_summary": run_summary,
            "version_labels": list(map(int, version_labels)),
        }) + "\n")
        for r in all_recs:
            f.write(json.dumps({"_type": "pred", **r}) + "\n")

    print(f"Saved version_summary.csv : {ver_csv}")
    print(f"Saved question_result.csv : {base_csv}")
    print(f"Saved summary.json        : {summary_path}")
    print(f"Saved detail.jsonl        : {detail_path}")
    return summary
