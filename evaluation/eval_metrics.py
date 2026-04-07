"""
Evaluation Metrics
=================================
Computes per-template and aggregate accuracy metrics from VQA module
output against ground-truth labels derived from duke_labels_full.csv.

Usage:
    python eval_metrics.py \
        --predictions  path/to/predictions.jsonl \
        --ground_truth path/to/duke_labels_full.csv \
        --split        path/to/eval_split.json \
        --output       path/to/results/

The predictions file must be a newline-delimited JSON file where each
line is a VQAResponse object (as defined in vqa_io_schema.json).
"""

import argparse
import json
import math
from pathlib import Path

import pandas as pd


# ---------------------------------------------------------------------------
# Ground-truth derivation
# ---------------------------------------------------------------------------

def build_ground_truth(csv_path: str) -> dict[str, dict[str, str]]:
    """
    Build a lookup table {video_id -> {qid -> answer_string}} from
    duke_labels_full.csv using the encoding defined in question_templates.json.

    Relies on the column names in data_description_cleaned.csv:
        File Name, Grade, Label, vocal_fold_immobile, glottic_insufficiency,
        blood, vocal_granulomas, subglottic_mass, secretions, laryngomalacia,
        supraglottic mass, leukoplakia, supraglottic edema, paresis, ...
    """
    df = pd.read_csv(csv_path)
    df["video_id"] = df["File Name"].astype(str).str.strip()
    gt = {}

    for _, row in df.iterrows():
        vid = row["video_id"]
        answers = {}

        # Q01 — referral
        answers["Q01"] = (
            "Referral recommended" if int(row.get("Label", 0)) == 1
            else "No referral required"
        )

        # Q02 — vocal cord movement
        immobile = int(row.get("vocal_fold_immobile", 0))
        paresis  = int(row.get("paresis", 0))
        if immobile:
            answers["Q02"] = "Immobile"
        elif paresis:
            answers["Q02"] = "Paresis (reduced movement)"
        else:
            answers["Q02"] = "Normal movement"

        # Q03 — glottic closure
        answers["Q03"] = (
            "Incomplete closure (glottic insufficiency)"
            if int(row.get("glottic_insufficiency", 0)) == 1
            else "Complete closure"
        )

        # Q04 — symmetry (derived from immobile/paresis)
        answers["Q04"] = (
            "Asymmetric" if (immobile or paresis) else "Symmetric"
        )

        # Q05 — laryngomalacia
        answers["Q05"] = (
            "Collapse present (laryngomalacia)"
            if int(row.get("laryngomalacia", 0)) == 1
            else "No collapse observed"
        )

        # Q06 — secretions
        answers["Q06"] = (
            "Pooling" if int(row.get("secretions", 0)) == 1
            else "No secretions visible"
        )

        # Q07 — leukoplakia
        answers["Q07"] = (
            "Present" if int(row.get("leukoplakia", 0)) == 1
            else "Not present"
        )

        # Q08 — vocal granulomas
        answers["Q08"] = (
            "Present" if int(row.get("vocal_granulomas", 0)) == 1
            else "Not present"
        )

        # Q09 — subglottic mass
        answers["Q09"] = (
            "Present" if int(row.get("subglottic_mass", 0)) == 1
            else "Not present"
        )

        # Q10 — supraglottic edema
        answers["Q10"] = (
            "Present" if int(row.get("supraglottic edema", 0)) == 1
            else "Not present"
        )

        # Q11 — blood
        answers["Q11"] = (
            "Present" if int(row.get("blood", 0)) == 1
            else "Not present"
        )

        # Q12 — severity grade
        grade_raw = str(row.get("Grade", "")).strip()
        grade_map = {
            "Grade 1": "Grade 1 (mild)",
            "Grade 2": "Grade 2 (moderate)",
            "Grade 3": "Grade 3 (severe)",
        }
        answers["Q12"] = grade_map.get(grade_raw, "Uncertain")

        gt[vid] = answers

    return gt


# ---------------------------------------------------------------------------
# Metrics helpers
# ---------------------------------------------------------------------------

def _safe_divide(num: float, denom: float) -> float:
    return num / denom if denom > 0 else float("nan")


def expected_calibration_error(
    confidences: list[float],
    corrects: list[bool],
    n_bins: int = 10,
) -> float:
    """Binned ECE over equal-width confidence bins."""
    bins = [[] for _ in range(n_bins)]
    for conf, correct in zip(confidences, corrects):
        idx = min(int(conf * n_bins), n_bins - 1)
        bins[idx].append((conf, correct))

    ece = 0.0
    n = len(confidences)
    for b in bins:
        if not b:
            continue
        avg_conf = sum(c for c, _ in b) / len(b)
        avg_acc  = sum(1 for _, ok in b if ok) / len(b)
        ece += (len(b) / n) * abs(avg_conf - avg_acc)
    return ece


# ---------------------------------------------------------------------------
# Main evaluation
# ---------------------------------------------------------------------------

QIDS = [f"Q{i:02d}" for i in range(1, 13)]

ANSWER_LABEL_MAP = {
    # Q01
    "Referral recommended":                      "Abnormal",
    "No referral required":                      "Normal",
    # Q02
    "Normal movement":                           "Normal",
    "Immobile":                                  "Abnormal",
    "Paresis (reduced movement)":                "Abnormal",
    # Q03
    "Complete closure":                          "Normal",
    "Incomplete closure (glottic insufficiency)":"Abnormal",
    # Q04
    "Symmetric":                                 "Normal",
    "Asymmetric":                                "Abnormal",
    # Q05
    "Collapse present (laryngomalacia)":         "Abnormal",
    "No collapse observed":                      "Normal",
    # Q06
    "Clearing":                                  "Normal",
    "Pooling":                                   "Abnormal",
    "No secretions visible":                     "Normal",
    # Q07-Q11 (present/not present)
    "Present":                                   "Abnormal",
    "Not present":                               "Normal",
    # Q12
    "Grade 1 (mild)":                            "Normal",
    "Grade 2 (moderate)":                        "Abnormal",
    "Grade 3 (severe)":                          "Abnormal",
    # universal
    "Uncertain":                                 "Uncertain",
}


def evaluate(
    predictions_path: str,
    ground_truth_csv: str,
    split_path: str | None,
    output_dir: str,
) -> None:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load ground truth
    gt = build_ground_truth(ground_truth_csv)

    # Apply split filter if provided
    eval_video_ids: set[str] | None = None
    if split_path:
        with open(split_path) as f:
            split_data = json.load(f)
        eval_video_ids = set(str(v) for v in split_data.get("test", []))
        print(f"Evaluating on {len(eval_video_ids)} test videos from split file.")

    # Load predictions
    predictions: list[dict] = []
    with open(predictions_path) as f:
        for line in f:
            line = line.strip()
            if line:
                predictions.append(json.loads(line))

    # Filter to eval split
    if eval_video_ids is not None:
        predictions = [p for p in predictions if p["video_id"] in eval_video_ids]

    print(f"Loaded {len(predictions)} predictions for evaluation.\n")

    # Accumulate per-template stats
    # Structure: {qid: {exact_match: [], correct_label: [], confidence: [], uncertain_count: int}}
    per_template: dict[str, dict] = {
        qid: {
            "exact_match": [],
            "correct_label": [],
            "confidence": [],
            "uncertain": 0,
            "total": 0,
        }
        for qid in QIDS
    }

    skipped = 0
    for pred in predictions:
        vid = pred.get("video_id", "")
        qid = pred.get("qid", "")

        if qid not in per_template:
            skipped += 1
            continue
        if vid not in gt:
            skipped += 1
            continue
        if qid not in gt[vid]:
            skipped += 1
            continue

        gt_answer       = gt[vid][qid]
        pred_answer     = pred.get("answer", "")
        pred_confidence = float(pred.get("confidence", 0.5))

        exact = (pred_answer.strip().lower() == gt_answer.strip().lower())

        gt_label   = ANSWER_LABEL_MAP.get(gt_answer, "Uncertain")
        pred_label = ANSWER_LABEL_MAP.get(pred_answer, "Uncertain")
        label_match = (
            pred_label == gt_label
            and gt_label != "Uncertain"
            and pred_label != "Uncertain"
        )

        stats = per_template[qid]
        stats["total"] += 1
        stats["exact_match"].append(exact)
        stats["correct_label"].append(label_match)
        stats["confidence"].append(pred_confidence)
        if pred_answer.strip() == "Uncertain":
            stats["uncertain"] += 1

    if skipped:
        print(f"Warning: {skipped} prediction(s) skipped (unknown video_id or qid).\n")

    # Compute per-template metrics
    rows = []
    all_exact, all_label, all_conf, all_correct = [], [], [], []

    for qid in QIDS:
        s = per_template[qid]
        n = s["total"]
        if n == 0:
            continue

        exact_acc  = _safe_divide(sum(s["exact_match"]), n)
        label_acc  = _safe_divide(sum(s["correct_label"]), n)
        uncertain_rate = _safe_divide(s["uncertain"], n)
        ece        = expected_calibration_error(s["confidence"], s["exact_match"])
        avg_conf   = _safe_divide(sum(s["confidence"]), n)

        rows.append({
            "qid":             qid,
            "n":               n,
            "exact_match_acc": round(exact_acc,  4),
            "label_acc":       round(label_acc,  4),
            "avg_confidence":  round(avg_conf,   4),
            "ece":             round(ece,         4),
            "uncertain_rate":  round(uncertain_rate, 4),
        })

        all_exact.extend(s["exact_match"])
        all_label.extend(s["correct_label"])
        all_conf.extend(s["confidence"])
        all_correct.extend(s["exact_match"])

    # Overall metrics
    overall = {
        "total_predictions": len(all_exact),
        "overall_exact_match_acc": round(_safe_divide(sum(all_exact), len(all_exact)), 4),
        "overall_label_acc":       round(_safe_divide(sum(all_label), len(all_label)), 4),
        "overall_ece":             round(expected_calibration_error(all_conf, all_correct), 4),
    }

    # Print table
    print(f"{'QID':<6} {'N':>5} {'ExactMatch':>12} {'LabelAcc':>10} {'AvgConf':>9} {'ECE':>7} {'Uncertain':>10}")
    print("-" * 65)
    for r in rows:
        print(
            f"{r['qid']:<6} {r['n']:>5} "
            f"{r['exact_match_acc']:>12.1%} "
            f"{r['label_acc']:>10.1%} "
            f"{r['avg_confidence']:>9.3f} "
            f"{r['ece']:>7.4f} "
            f"{r['uncertain_rate']:>10.1%}"
        )
    print("-" * 65)
    print(
        f"{'OVERALL':<6} {overall['total_predictions']:>5} "
        f"{overall['overall_exact_match_acc']:>12.1%} "
        f"{overall['overall_label_acc']:>10.1%} "
        f"{'':>9} "
        f"{overall['overall_ece']:>7.4f}"
    )

    # Save outputs
    results = {
        "overall": overall,
        "per_template": rows,
    }
    results_path = output_dir / "eval_results.json"
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)

    df_out = pd.DataFrame(rows)
    csv_path = output_dir / "eval_results.csv"
    df_out.to_csv(csv_path, index=False)

    print(f"\nResults saved to {output_dir}/")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ENHANCE VQA evaluation metrics.")
    parser.add_argument("--predictions",  required=True, help="Path to predictions.jsonl")
    parser.add_argument("--ground_truth", required=True, help="Path to duke_labels_full.csv")
    parser.add_argument("--split",        default=None,  help="Path to eval_split.json (optional)")
    parser.add_argument("--output",       default="results", help="Output directory")
    args = parser.parse_args()

    evaluate(
        predictions_path=args.predictions,
        ground_truth_csv=args.ground_truth,
        split_path=args.split,
        output_dir=args.output,
    )
