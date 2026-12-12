"""Validation-stage threshold selection and release freeze (validation only; test is never loaded).

    python -m src.evaluate --splits data/processed/split_v3/splits.csv --candidate artifacts/baseline_v3 \
        --comparator artifacts/cnn_e60_v3 --release-id r1-baseline_v3 --expect-counts 1795 235 1764 198

1. Cohort: validation rows of --splits in the primary cohort (src.train_baseline.validation_cohorts:
   one representative per reviewed group; excluded images are already absent from split v3).
2. Scoring: candidate and comparator bundles are loaded with src.predict.load_bundle and scored with
   src.predict.score_sources (the CLI path) at full float64 precision. The candidate's scores are also
   checked against its saved validation_scores.csv (6-decimal rounding, tolerance 5e-7).
3. Threshold rule: every distinct candidate score is a possible threshold, flag = score >= threshold.
   Among thresholds with anomaly recall >= --min-recall (tested exactly as TP*den >= num*P), choose the
   highest precision; break ties by higher recall, then higher threshold.
4. Acceptance: --expect-counts TP FP TN FN stops before freezing if the confusion counts differ.
5. Freeze: a loadable bundle is staged under artifacts/release/.staging-<id>, verified through the
   CLI (python -m src.predict) on a folder of the cohort's crops (identical scores, flags equal to
   score >= threshold, identical counts), then renamed to artifacts/release/<id>. Existing releases
   are never overwritten; artifacts/release/LATEST.json points to the newest one. Source bundles are
   only read.
"""

from __future__ import annotations

import argparse
import json
import platform
import shutil
import tempfile
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd

from . import predict
from .predict import file_sha256, load_bundle, score_sources
from .train_baseline import TOP_K, metrics, sha256, validation_cohorts

ROOT = Path(__file__).resolve().parents[1]
RELEASES = ROOT / "artifacts/release"
RULE = ("Highest precision among thresholds with anomaly recall >= {min_recall}; ties broken by higher recall, "
        "then higher threshold. Candidate thresholds are the distinct validation scores; flag = score >= threshold.")


def select_threshold(y: np.ndarray, score: np.ndarray, min_recall: float = 0.9) -> dict:
    """Apply the selection rule. y is 0/1, score is float. Returns threshold and confusion counts."""
    y = np.asarray(y).astype(int)
    score = np.asarray(score, dtype=np.float64)
    positives, negatives = int(y.sum()), int(len(y) - y.sum())
    if positives == 0:
        raise ValueError("No anomalies in the cohort; recall is undefined.")
    order = np.argsort(-score, kind="stable")
    s, yy = score[order], y[order]
    tp, fp = np.cumsum(yy), np.cumsum(1 - yy)
    last = np.r_[s[1:] != s[:-1], True]          # score >= t includes every tie of t
    thresholds, tp, fp = s[last], tp[last], fp[last]
    target = Fraction(str(min_recall))
    eligible = np.flatnonzero(tp * target.denominator >= target.numerator * positives)
    if len(eligible) == 0:
        raise ValueError(f"No threshold reaches recall {min_recall}")
    best = max(eligible, key=lambda i: (Fraction(int(tp[i]), int(tp[i] + fp[i])), int(tp[i]), thresholds[i]))
    t = float(thresholds[best])
    return confusion(y, score, t) | {"n_candidate_thresholds": int(len(thresholds)), "n_eligible": int(len(eligible))}


def confusion(y, score, threshold) -> dict:
    y = np.asarray(y).astype(int)
    flag = np.asarray(score, dtype=np.float64) >= threshold
    tp, fp = int((flag & (y == 1)).sum()), int((flag & (y == 0)).sum())
    fn, tn = int((~flag & (y == 1)).sum()), int((~flag & (y == 0)).sum())
    return {"threshold": float(threshold), "tp": tp, "fp": fp, "tn": tn, "fn": fn,
            "precision": tp / (tp + fp) if tp + fp else 0.0, "recall": tp / (tp + fn),
            "specificity": tn / (tn + fp), "false_alerts_per_100_normal": 100 * fp / (tn + fp),
            "flagged": int(flag.sum()), "n": int(len(y))}


def load_cohort(splits_csv: Path) -> pd.DataFrame:
    splits = pd.read_csv(splits_csv, dtype={"image_id": str})
    val = splits[splits.split == "validation"].reset_index(drop=True)
    cohort = val[validation_cohorts(val)["primary"]].reset_index(drop=True)
    assert set(cohort.split) == {"validation"}
    return cohort


def score_cohort(bundle_dir: Path, cohort: pd.DataFrame):
    bundle = load_bundle(bundle_dir)
    table = score_sources(((Path(p).name, ROOT / p) for p in cohort.path), bundle)
    if (table.status != "ok").any():
        raise SystemExit(f"{bundle_dir}: {int((table.status != 'ok').sum())} validation crops failed to load")
    scores = table.set_index("image_id").anomaly_score.astype(np.float64)
    return bundle, scores.loc[cohort.image_id].to_numpy()


def per_label_recall(cohort, score, threshold) -> dict:
    out = {}
    for label, rows in cohort[cohort.is_anomaly == 1].groupby("original_label"):
        flagged = score[rows.index] >= threshold
        out[label] = {"n": int(len(rows)), "recall": float(flagged.mean()), "missed": int((~flagged).sum())}
    return out


def summary(cohort, score, chosen) -> dict:
    y = cohort.is_anomaly.to_numpy()
    m = metrics(y, score, pd.to_numeric(cohort.image_id).to_numpy(), cohort.original_label.to_numpy())
    return {"average_precision": m["average_precision"], "roc_auc": m["roc_auc"],
            f"anomalies_in_top_{TOP_K}": m[f"hits_at_{TOP_K}"], "k": m["k"],
            "scenario_2pct_precision_at_20": m["scenario_2pct_precision_at_20"],
            "auc_by_label_vs_normal": m["auc_by_label_vs_normal"],
            "at_threshold": chosen, "recall_by_label_at_threshold": per_label_recall(cohort, score, chosen["threshold"])}


def verify_with_cli(release_dir: Path, cohort: pd.DataFrame, score: np.ndarray, chosen: dict) -> dict:
    """Run the shared CLI on a folder of the cohort's crops and compare with the in-memory result."""
    with tempfile.TemporaryDirectory() as tmp:
        folder, out = Path(tmp) / "crops", Path(tmp) / "queue.csv"
        folder.mkdir()
        for p in cohort.path:
            shutil.copyfile(ROOT / p, folder / Path(p).name)
        predict.main(["--bundle", str(release_dir), "--input", str(folder), "--out", str(out)])
        queue = pd.read_csv(out, dtype={"image_id": str, "review_flag": str}, keep_default_na=False)
    expected = pd.Series(score, index=cohort.image_id)
    got = queue.set_index("image_id").anomaly_score.astype(np.float64).loc[cohort.image_id]
    flags = queue.set_index("image_id").review_flag.loc[cohort.image_id]
    counts = confusion(cohort.is_anomaly.to_numpy(), got.to_numpy(), chosen["threshold"])
    result = {
        "rows": len(queue), "all_ok": bool((queue.status == "ok").all()),
        "max_abs_score_diff": float(np.abs(got.to_numpy() - expected.to_numpy()).max()),
        "flags_match_rule": bool((flags == np.where(got >= chosen["threshold"], "true", "false")).all()),
        "counts_match": all(counts[k] == chosen[k] for k in ("tp", "fp", "tn", "fn")),
        "model_versions": sorted(set(queue.model_version)),
    }
    result["pass"] = bool(result["all_ok"] and result["rows"] == len(cohort) and result["max_abs_score_diff"] == 0.0
                          and result["flags_match_rule"] and result["counts_match"] and len(result["model_versions"]) == 1)
    return result


def freeze(args, cohort, candidate_bundle, score, chosen, comparator, saved_check):
    meta = json.loads((args.candidate / "bundle.json").read_text(encoding="utf-8"))
    weights = args.candidate / meta["model_file"]
    weights_sha = file_sha256(weights)
    if meta.get("weights_sha256") not in (None, weights_sha):
        raise SystemExit("Candidate weights do not match its recorded weights_sha256")
    final, staging = RELEASES / args.release_id, RELEASES / f".staging-{args.release_id}"
    if final.exists():
        raise SystemExit(f"{final} already exists; releases are immutable. Choose a new --release-id.")
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)

    for name in (meta["model_file"], "preprocess.json"):
        shutil.copyfile(args.candidate / name, staging / name)
    release_version = f"release-{args.release_id}-{candidate_bundle.model_version}"
    candidate_summary = summary(cohort, score, chosen)
    bundle = dict(meta)
    bundle.update({
        "model_version": release_version, "weights_sha256": weights_sha, "threshold": chosen["threshold"],
        "threshold_rule": RULE.format(min_recall=args.min_recall),
        "release": {"id": args.release_id, "source_bundle": args.candidate.relative_to(ROOT).as_posix(),
                    "source_model_version": candidate_bundle.model_version, "release_json": "release.json"},
        "validation": candidate_summary,
    })
    (staging / "bundle.json").write_text(json.dumps(bundle, indent=2, default=str), encoding="utf-8")
    pd.DataFrame({"image_id": cohort.image_id, "original_label": cohort.original_label,
                  "is_anomaly": cohort.is_anomaly, "anomaly_score": [repr(float(s)) for s in score],
                  "review_flag": np.where(score >= chosen["threshold"], "true", "false")}
                 ).sort_values("anomaly_score", key=lambda c: -c.astype(float), kind="stable").to_csv(
        staging / "validation_scores.csv", index=False)

    verification = verify_with_cli(staging, cohort, score, chosen)
    if not verification["pass"]:
        shutil.rmtree(staging)
        raise SystemExit(f"CLI verification failed; nothing frozen: {verification}")

    release = {
        "release_id": args.release_id, "model_version": release_version, "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "stage": "validation only; the test split was not loaded",
        "candidate": {"bundle": args.candidate.relative_to(ROOT).as_posix(), "model_type": meta["model_type"],
                      "candidate": meta.get("candidate"), "model_version": candidate_bundle.model_version,
                      "weights_file": meta["model_file"], "weights_sha256": weights_sha},
        "threshold": chosen["threshold"], "threshold_repr": repr(chosen["threshold"]),
        "selection_rule": RULE.format(min_recall=args.min_recall), "min_recall": args.min_recall,
        "split": {"path": args.splits.relative_to(ROOT).as_posix(), "sha256": sha256(args.splits),
                  "cohort": "validation primary (one representative per reviewed group)", "n": int(len(cohort)),
                  "anomalies": int(cohort.is_anomaly.sum())},
        "preprocess": meta["preprocess"], "preprocess_version": meta.get("preprocess_version"),
        "features": meta["features"], "features_version": meta.get("features_version"),
        "positive_label": meta["positive_label"], "positive_meaning": meta.get("positive_meaning"),
        "validation": candidate_summary, "saved_score_check": saved_check, "comparator": comparator,
        "cli_verification": verification,
        "environment": {"python": platform.python_version(), "platform": platform.platform()},
    }
    (staging / "release.json").write_text(json.dumps(release, indent=2, default=str), encoding="utf-8")
    staging.rename(final)
    (RELEASES / "LATEST.json").write_text(json.dumps({"release_id": args.release_id, "path": final.relative_to(ROOT).as_posix(),
                                                      "model_version": release_version}, indent=2), encoding="utf-8")
    return final, release


def load_release(release_dir: Path | None = None):
    """Load a frozen release as a scoring bundle (default: artifacts/release/LATEST.json)."""
    if release_dir is None:
        latest = json.loads((RELEASES / "LATEST.json").read_text(encoding="utf-8"))
        release_dir = ROOT / latest["path"]
    bundle = load_bundle(Path(release_dir))
    if bundle.threshold is None:
        raise ValueError(f"{release_dir} has no threshold; it is not a frozen release")
    return bundle


def write_report(path: Path, release: dict):
    v, c = release["validation"], release["comparator"]
    t = v["at_threshold"]
    lines = [
        f"# Release {release['release_id']} - validation freeze", "",
        f"Model version `{release['model_version']}`. {release['stage'].capitalize()}.", "",
        f"* Split `{release['split']['path']}` SHA-256 `{release['split']['sha256']}`; cohort: {release['split']['cohort']}, "
        f"{release['split']['n']:,} images ({release['split']['anomalies']:,} anomalies).",
        f"* Weights `{release['candidate']['weights_file']}` SHA-256 `{release['candidate']['weights_sha256']}`.",
        f"* Rule: {release['selection_rule']}",
        f"* Threshold: `{release['threshold_repr']}`.", "",
        "| Model | AP | ROC-AUC | Top 20 | Threshold | TP | FP | TN | FN | Precision | Recall | False alerts /100 normal |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for name, s in ((f"{release['candidate']['bundle']} (selected)", v), (f"{c['bundle']} (comparator)", c["validation"])):
        a = s["at_threshold"]
        lines.append(f"| {name} | {s['average_precision']:.4f} | {s['roc_auc']:.4f} | {s[f'anomalies_in_top_{TOP_K}']}/{s['k']} | "
                     f"{a['threshold']:.6f} | {a['tp']:,} | {a['fp']:,} | {a['tn']:,} | {a['fn']:,} | {a['precision']:.4f} | "
                     f"{a['recall']:.4f} | {a['false_alerts_per_100_normal']:.2f} |")
    lines += ["", "The comparator's threshold applies the same rule to its own scores and is recorded for reference only.", "",
              "## Recall by anomaly label at the frozen threshold", "",
              pd.DataFrame(v["recall_by_label_at_threshold"]).T.astype({"n": int, "missed": int})
              .assign(recall=lambda d: d.recall.map("{:.3f}".format)).to_markdown(), "",
              "## Verification", "",
              f"* Saved-score check: max |score - saved 6-decimal score| = {release['saved_score_check']['max_abs_diff']:.2e} "
              f"over {release['saved_score_check']['n']:,} images.",
              f"* CLI (`python -m src.predict`) on the cohort's crops: {release['cli_verification']['rows']:,} rows, "
              f"max score difference {release['cli_verification']['max_abs_score_diff']:.1e}, flags follow score >= threshold: "
              f"{release['cli_verification']['flags_match_rule']}, counts reproduced: {release['cli_verification']['counts_match']}.", ""]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--splits", type=Path, default=ROOT / "data/processed/split_v3/splits.csv")
    parser.add_argument("--candidate", type=Path, default=ROOT / "artifacts/baseline_v3")
    parser.add_argument("--comparator", type=Path, default=ROOT / "artifacts/cnn_e60_v3")
    parser.add_argument("--release-id", default="r1-baseline_v3")
    parser.add_argument("--min-recall", type=float, default=0.9)
    parser.add_argument("--expect-counts", type=int, nargs=4, metavar=("TP", "FP", "TN", "FN"),
                        help="Stop before freezing unless the candidate's confusion counts match.")
    parser.add_argument("--report", type=Path, default=ROOT / "reports/v3/release_validation.md")
    parser.add_argument("--dry-run", action="store_true", help="Select and report, but freeze nothing.")
    args = parser.parse_args(argv)
    args.splits, args.candidate, args.comparator, args.report = (p.resolve() for p in (args.splits, args.candidate, args.comparator, args.report))

    cohort = load_cohort(args.splits)
    y = cohort.is_anomaly.to_numpy()
    print(f"Validation primary cohort: {len(cohort)} images, {int(y.sum())} anomalies (test not loaded)")

    candidate_bundle, score = score_cohort(args.candidate, cohort)
    meta = json.loads((args.candidate / "bundle.json").read_text(encoding="utf-8"))
    saved = pd.read_csv(args.candidate / "validation_scores.csv", dtype={"image_id": str}).set_index("image_id")[meta["candidate"]]
    diff = np.abs(score - saved.loc[cohort.image_id].to_numpy())
    saved_check = {"n": int(len(diff)), "max_abs_diff": float(diff.max()), "tolerance": 5e-7, "pass": bool(diff.max() <= 5e-7 + 1e-12)}
    if not saved_check["pass"]:
        raise SystemExit(f"Live scores disagree with saved validation scores (max {diff.max():.3e}); check preprocessing.")

    chosen = select_threshold(y, score, args.min_recall)
    print(f"Candidate {candidate_bundle.model_version}: threshold {chosen['threshold']!r} TP {chosen['tp']} FP {chosen['fp']} "
          f"TN {chosen['tn']} FN {chosen['fn']} precision {chosen['precision']:.4f} recall {chosen['recall']:.4f}")
    if args.expect_counts:
        expected = dict(zip(("tp", "fp", "tn", "fn"), args.expect_counts))
        if any(chosen[k] != v for k, v in expected.items()):
            raise SystemExit(f"Acceptance check failed: expected {expected}, got "
                             f"{ {k: chosen[k] for k in expected} }. Cohort n={len(cohort)}, saved-score max diff "
                             f"{saved_check['max_abs_diff']:.2e}. Investigate preprocessing, cohort and rounding before freezing.")
        print("Acceptance check passed:", expected)

    comp_bundle, comp_score = score_cohort(args.comparator, cohort)
    comparator = {"bundle": args.comparator.relative_to(ROOT).as_posix(), "model_version": comp_bundle.model_version,
                  "validation": summary(cohort, comp_score, select_threshold(y, comp_score, args.min_recall))}
    ct = comparator["validation"]["at_threshold"]
    print(f"Comparator {comp_bundle.model_version}: threshold {ct['threshold']!r} TP {ct['tp']} FP {ct['fp']} TN {ct['tn']} FN {ct['fn']}")

    if args.dry_run:
        print("Dry run: nothing frozen.")
        return
    final, release = freeze(args, cohort, candidate_bundle, score, chosen, comparator, saved_check)
    write_report(args.report, release)
    print(f"Frozen {release['model_version']} at {final}; CLI verification passed. Report: {args.report}")


if __name__ == "__main__":
    main()
