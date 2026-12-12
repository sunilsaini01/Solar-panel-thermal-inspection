"""Final, one-time test evaluation of a frozen release (model and threshold fixed).

    python -m src.final_eval                 # first run: verify, save cohorts, score once, report
    python -m src.final_eval                 # later runs: reuse saved predictions, regenerate reports

Order of operations (each step must pass before the next):
1. Verify the release: LATEST.json -> release dir; weights SHA-256 equals release.json and bundle.json;
   the split file's SHA-256 equals the one recorded at freeze; bundle threshold equals release.json.
2. Save cohort IDs and definitions (cohorts.csv, cohorts.json) from the v3 split and
   reports/v3/test_overlap.csv, before any test image is scored:
     primary      test images never in an earlier train/validation set (v1 and v2 test)
     secondary    every current test image
     sensitivity  primary minus images shown in a near-duplicate review gallery and minus images with an
                  uncertain or pending (unreviewed) near-duplicate link to a training image
3. Score every secondary image once with the release through src.predict (the CLI scoring path) and save
   predictions.csv plus scoring_run.json (hashes). If predictions.csv exists, it is never rescored: its
   hash, model version, threshold and cohort file are checked and the saved scores are reused.
4. Derive all three cohorts' metrics from that one prediction file: metrics.json, final_evaluation.md,
   model_card.md and a gallery of the primary cohort's false alerts and missed faults.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from math import sqrt
from pathlib import Path

import numpy as np
import pandas as pd

from .evaluate import RELEASES, confusion
from .predict import file_sha256, load_bundle, score_sources
from .train_baseline import TOP_K, precision_at_k
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/v3/final_test"
COHORTS = ("primary", "secondary", "sensitivity")
DEFINITIONS = {
    "primary": "Current (split v3) test images that were in the test partition of both split v1 and split v2, "
               "i.e. never assigned to any earlier training or validation set (never_in_development).",
    "secondary": "All current (split v3) test images.",
    "sensitivity": "Primary images remaining after removing those shown in a near-duplicate review gallery "
                   "(viewed_in_review_gallery) and those with an uncertain or pending near-duplicate link to a "
                   "training image (uncertain_link_to_train, unreviewed_link_to_train).",
}
SMALL_N = 20


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for k successes in n trials."""
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    centre, half = (p + z * z / (2 * n)) / (1 + z * z / n), z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (max(0.0, centre - half), min(1.0, centre + half))


# ---------------------------------------------------------------- 1. release verification
def verify_release(release_dir: Path | None = None) -> dict:
    latest = json.loads((RELEASES / "LATEST.json").read_text(encoding="utf-8"))
    release_dir = Path(release_dir) if release_dir else ROOT / latest["path"]
    release = json.loads((release_dir / "release.json").read_text(encoding="utf-8"))
    bundle = json.loads((release_dir / "bundle.json").read_text(encoding="utf-8"))
    weights_sha = file_sha256(release_dir / release["candidate"]["weights_file"])
    split_path = ROOT / release["split"]["path"]
    split_sha = file_sha256(split_path)
    checks = {
        "latest_points_here": (ROOT / latest["path"]).resolve() == release_dir.resolve(),
        "weights_sha_matches_release": weights_sha == release["candidate"]["weights_sha256"],
        "weights_sha_matches_bundle": weights_sha == bundle["weights_sha256"],
        "split_sha_matches_release": split_sha == release["split"]["sha256"],
        "threshold_matches": bundle["threshold"] == release["threshold"] and repr(bundle["threshold"]) == release["threshold_repr"],
        "model_version_matches": bundle["model_version"] == release["model_version"],
    }
    if not all(checks.values()):
        raise SystemExit(f"Release verification failed; nothing scored: {checks}")
    result = {"release_dir": release_dir.resolve().relative_to(ROOT).as_posix(), "release_id": release["release_id"],
              "model_version": release["model_version"], "threshold": release["threshold"],
              "threshold_repr": release["threshold_repr"], "selection_rule": release["selection_rule"],
              "weights_sha256": weights_sha, "split_path": release["split"]["path"], "split_sha256": split_sha,
              "checks": checks, "pass": True}
    return result


# ---------------------------------------------------------------- 2. cohorts
def build_cohorts(splits_csv: Path, overlap_csv: Path) -> pd.DataFrame:
    splits = pd.read_csv(splits_csv, dtype={"image_id": str})
    test = splits[splits.split == "test"].set_index("image_id")
    overlap = pd.read_csv(overlap_csv, dtype={"image_id": str}).set_index("image_id")
    if set(overlap.index) != set(test.index):
        raise SystemExit("test_overlap.csv does not cover exactly the current test partition")
    o = overlap.loc[test.index]
    if not (o.original_label.eq(test.original_label).all() and o.is_anomaly.eq(test.is_anomaly).all()):
        raise SystemExit("test_overlap.csv labels disagree with the split")
    for col in ("uncertain_link_to_train", "unreviewed_link_to_train"):
        if not o[col].astype(bool).eq(test[col].astype(bool)).all():
            raise SystemExit(f"{col} disagrees between test_overlap.csv and the split")
    viewed = o.viewed_in_review_gallery.astype(bool)
    uncertain, pending = o.uncertain_link_to_train.astype(bool), o.unreviewed_link_to_train.astype(bool)
    primary = o.never_in_development.astype(bool)
    reasons = [";".join(n for n, f in (("gallery_viewed", v), ("uncertain_link", u), ("pending_link", p)) if f)
               for v, u, p in zip(viewed, uncertain, pending)]
    cohorts = pd.DataFrame({
        "image_id": test.index, "path": test.path.to_numpy(), "original_label": test.original_label.to_numpy(),
        "is_anomaly": test.is_anomaly.astype(int).to_numpy(), "v1_split": o.v1_split.to_numpy(), "v2_split": o.v2_split.to_numpy(),
        "in_primary": primary.to_numpy(), "in_secondary": True,
        "in_sensitivity": (primary & ~viewed & ~uncertain & ~pending).to_numpy(),
        "sensitivity_exclusion_reason": [r if p else "" for r, p in zip(reasons, primary)],
    })
    return cohorts.sort_values("image_id", key=lambda s: s.astype(int)).reset_index(drop=True)


def cohort_definitions(cohorts: pd.DataFrame, splits_csv: Path, overlap_csv: Path) -> dict:
    out = {"created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "sources": {"splits": {"path": splits_csv.relative_to(ROOT).as_posix(), "sha256": file_sha256(splits_csv)},
                       "test_overlap": {"path": overlap_csv.relative_to(ROOT).as_posix(), "sha256": file_sha256(overlap_csv)}},
           "cohorts": {}}
    for name in COHORTS:
        c = cohorts[cohorts[f"in_{name}"]]
        out["cohorts"][name] = {"definition": DEFINITIONS[name], "n": int(len(c)), "anomalies": int(c.is_anomaly.sum()),
                                "normal": int((c.is_anomaly == 0).sum()),
                                "by_label": {k: int(v) for k, v in c.original_label.value_counts().sort_index().items()}}
    excluded = cohorts[cohorts.in_primary & ~cohorts.in_sensitivity]
    out["sensitivity_exclusions"] = excluded[["image_id", "original_label", "sensitivity_exclusion_reason"]].to_dict("records")
    return out


def save_or_check_cohorts(cohorts: pd.DataFrame, definitions: dict, out: Path) -> str:
    """Write cohorts on the first run; afterwards require the rebuilt cohorts to equal the saved ones."""
    path = out / "cohorts.csv"
    if path.exists():
        saved = pd.read_csv(path, dtype={"image_id": str, "sensitivity_exclusion_reason": str}, keep_default_na=False)
        rebuilt = cohorts.astype({"sensitivity_exclusion_reason": str})
        if not saved[rebuilt.columns].astype(str).equals(rebuilt.astype(str)):
            raise SystemExit(f"{path} differs from the cohorts rebuilt from the split and overlap files")
        return file_sha256(path)
    out.mkdir(parents=True, exist_ok=True)
    cohorts.to_csv(path, index=False)
    (out / "cohorts.json").write_text(json.dumps(definitions | {"cohorts_csv_sha256": file_sha256(path)}, indent=2),
                                      encoding="utf-8")
    return file_sha256(path)


# ---------------------------------------------------------------- 3. score once
def score_once(release: dict, cohorts: pd.DataFrame, cohorts_sha: str, out: Path) -> pd.DataFrame:
    pred_path, run_path = out / "predictions.csv", out / "scoring_run.json"
    if pred_path.exists():
        run = json.loads(run_path.read_text(encoding="utf-8"))
        checks = {"predictions_sha": file_sha256(pred_path) == run["predictions_sha256"],
                  "model_version": run["model_version"] == release["model_version"],
                  "threshold": run["threshold_repr"] == release["threshold_repr"],
                  "cohorts_sha": run["cohorts_csv_sha256"] == cohorts_sha}
        if not all(checks.values()):
            raise SystemExit(f"Saved predictions fail their checks; refusing to rescore: {checks}")
        print(f"Reusing saved predictions from {run['scored_utc']} (not rescored)")
        return read_predictions(pred_path)

    bundle = load_bundle(ROOT / release["release_dir"])
    assert bundle.threshold == release["threshold"] and bundle.model_version == release["model_version"]
    table = score_sources(((Path(p).name, ROOT / p) for p in cohorts.path), bundle)
    if (table.status != "ok").any() or len(table) != len(cohorts):
        raise SystemExit(f"{int((table.status != 'ok').sum())} test crops failed to load; nothing saved")
    s = table.set_index("image_id")
    pred = cohorts.drop(columns=["path", "sensitivity_exclusion_reason"]).copy()
    pred["anomaly_score"] = s.anomaly_score.astype(np.float64).loc[pred.image_id].to_numpy()
    pred["review_flag"] = s.review_flag.loc[pred.image_id].astype(bool).to_numpy()
    assert (pred.review_flag == (pred.anomaly_score >= release["threshold"])).all()
    pred["model_version"] = bundle.model_version
    pred = pred.sort_values(["anomaly_score", "image_id"], ascending=[False, True],
                            key=lambda c: c.astype(int) if c.name == "image_id" else c, kind="stable")
    written = pred.assign(anomaly_score=[repr(float(v)) for v in pred.anomaly_score],
                          review_flag=np.where(pred.review_flag, "true", "false"))
    written.to_csv(pred_path, index=False)
    run = {"scored_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "n_scored": int(len(pred)),
           "scoring_path": "src.predict.load_bundle + src.predict.score_sources (same code as python -m src.predict)",
           "release_id": release["release_id"], "model_version": release["model_version"],
           "threshold_repr": release["threshold_repr"], "weights_sha256": release["weights_sha256"],
           "split_sha256": release["split_sha256"], "cohorts_csv_sha256": cohorts_sha,
           "predictions_sha256": file_sha256(pred_path)}
    run_path.write_text(json.dumps(run, indent=2), encoding="utf-8")
    print(f"Scored {len(pred)} test images once; saved {pred_path.relative_to(ROOT).as_posix()}")
    return read_predictions(pred_path)


def read_predictions(path: Path) -> pd.DataFrame:
    pred = pd.read_csv(path, dtype={"image_id": str, "review_flag": str}, keep_default_na=False)
    pred["anomaly_score"] = pred.anomaly_score.astype(np.float64)
    pred["review_flag"] = pred.review_flag.map({"true": True, "false": False})
    for c in ("in_primary", "in_secondary", "in_sensitivity"):
        pred[c] = pred[c].astype(str).eq("True")
    return pred


# ---------------------------------------------------------------- 4. metrics and reports
def cohort_metrics(rows: pd.DataFrame, threshold: float) -> dict:
    y, s = rows.is_anomaly.to_numpy().astype(int), rows.anomaly_score.to_numpy()
    hits, k = precision_at_k(y, s, rows.image_id.astype(int).to_numpy())
    c = confusion(y, s, threshold)
    flagged = s >= threshold
    by_label = {}
    for label, grp in rows[rows.is_anomaly == 1].groupby("original_label"):
        found = int(flagged[grp.index.map(rows.index.get_loc)].sum())
        lo, hi = wilson(found, len(grp))
        by_label[label] = {"detected": found, "total": int(len(grp)), "recall": found / len(grp),
                           "recall_ci95": [lo, hi], "small_count": len(grp) < SMALL_N}
    normal = rows.is_anomaly == 0
    return {"n": int(len(y)), "anomalies": int(y.sum()), "normal": int(normal.sum()),
            "average_precision": float(average_precision_score(y, s)), "roc_auc": float(roc_auc_score(y, s)),
            f"anomalies_in_top_{TOP_K}": hits, "k": k, "threshold": threshold,
            **{key: c[key] for key in ("tp", "fp", "tn", "fn", "precision", "recall", "specificity",
                                       "false_alerts_per_100_normal", "flagged")},
            "precision_ci95": list(wilson(c["tp"], c["tp"] + c["fp"])), "recall_ci95": list(wilson(c["tp"], c["tp"] + c["fn"])),
            "false_alerts_per_100_normal_ci95": [100 * v for v in wilson(c["fp"], c["fp"] + c["tn"])],
            "recall_by_label": by_label}


def all_metrics(pred: pd.DataFrame, release: dict) -> dict:
    out = {}
    for name in COHORTS:
        rows = pred[pred[f"in_{name}"]].reset_index(drop=True)
        out[name] = cohort_metrics(rows, release["threshold"])
    return out


def validation_reference(release_dir: Path) -> dict:
    v = json.loads((release_dir / "release.json").read_text(encoding="utf-8"))["validation"]
    a = v["at_threshold"]
    return {"n": a["n"], "average_precision": v["average_precision"], "roc_auc": v["roc_auc"],
            f"anomalies_in_top_{TOP_K}": v[f"anomalies_in_top_{TOP_K}"], "k": v["k"],
            **{key: a[key] for key in ("tp", "fp", "tn", "fn", "precision", "recall", "false_alerts_per_100_normal")}}


def fmt_ci(ci, scale=1.0, digits=3):
    return f"{ci[0] * scale:.{digits}f}-{ci[1] * scale:.{digits}f}"


def headline_table(metrics: dict, val: dict) -> list[str]:
    lines = ["| Cohort | n (faults / normal) | AP | ROC-AUC | Faults in top 20 | TP | FP | TN | FN | Precision (95% CI) | "
             "Recall (95% CI) | False alerts / 100 normal (95% CI) |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    names = {"primary": "**Primary: never in development**", "secondary": "Secondary: all current test",
             "sensitivity": "Sensitivity: primary, no gallery/uncertain/pending links"}
    for name in ("primary", "sensitivity", "secondary"):
        m = metrics[name]
        lines.append(f"| {names[name]} | {m['n']:,} ({m['anomalies']:,} / {m['normal']:,}) | {m['average_precision']:.4f} | "
                     f"{m['roc_auc']:.4f} | {m[f'anomalies_in_top_{TOP_K}']}/{m['k']} | {m['tp']:,} | {m['fp']:,} | {m['tn']:,} | "
                     f"{m['fn']:,} | {m['precision']:.3f} ({fmt_ci(m['precision_ci95'])}) | {m['recall']:.3f} "
                     f"({fmt_ci(m['recall_ci95'])}) | {m['false_alerts_per_100_normal']:.1f} "
                     f"({fmt_ci(m['false_alerts_per_100_normal_ci95'], 1, 1)}) |")
    lines.append(f"| Validation (threshold chosen here) | {val['n']:,} | {val['average_precision']:.4f} | {val['roc_auc']:.4f} | "
                 f"{val[f'anomalies_in_top_{TOP_K}']}/{val['k']} | {val['tp']:,} | {val['fp']:,} | {val['tn']:,} | {val['fn']:,} | "
                 f"{val['precision']:.3f} | {val['recall']:.3f} | {val['false_alerts_per_100_normal']:.1f} |")
    return lines


def recall_table(metrics: dict) -> list[str]:
    labels = sorted(metrics["secondary"]["recall_by_label"])
    lines = ["| Anomaly type | Primary detected / total | Primary recall (95% CI) | Sensitivity detected / total | "
             "Secondary detected / total | Secondary recall (95% CI) |", "|---|---|---|---|---|---|"]
    for label in labels:
        cells = []
        for name in ("primary", "sensitivity", "secondary"):
            r = metrics[name]["recall_by_label"].get(label)
            if r is None:
                cells.append(("0 / 0", "n/a"))
                continue
            mark = " ⚠" if r["small_count"] else ""
            cells.append((f"{r['detected']} / {r['total']}{mark}", f"{r['recall']:.2f} ({fmt_ci(r['recall_ci95'], digits=2)})"))
        lines.append(f"| {label} | {cells[0][0]} | {cells[0][1]} | {cells[1][0]} | {cells[2][0]} | {cells[2][1]} |")
    return lines


def make_gallery(pred: pd.DataFrame, cohorts: pd.DataFrame, threshold: float, path: Path, per_row: int = 8) -> dict:
    """Primary cohort: highest-scoring false alerts and lowest-scoring missed faults, raw pixels, enlarged."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image

    rows = pred[pred.in_primary]
    fa = rows[(rows.is_anomaly == 0) & rows.review_flag].sort_values("anomaly_score", ascending=False).head(per_row)
    miss = rows[(rows.is_anomaly == 1) & ~rows.review_flag].sort_values("anomaly_score").head(per_row)
    paths = cohorts.set_index("image_id").path
    fig, axes = plt.subplots(2, per_row, figsize=(per_row * 1.25, 2 * 2.35), dpi=150)
    for r, (title, sel) in enumerate((("False alerts (normal, flagged) - highest scores", fa),
                                      ("Missed faults (not flagged) - lowest scores", miss))):
        for c in range(per_row):
            ax = axes[r, c]
            ax.set_xticks([]), ax.set_yticks([])
            for side in ax.spines.values():
                side.set_visible(False)
            if c >= len(sel):
                continue
            item = sel.iloc[c]
            img = Image.open(ROOT / paths[item.image_id]).convert("L")
            if img.width > img.height:
                img = img.transpose(Image.Transpose.ROTATE_90)
            ax.imshow(np.asarray(img), cmap="gray", interpolation="nearest")
            label = "No-Anomaly" if item.is_anomaly == 0 else item.original_label
            ax.set_xlabel(f"#{item.image_id}\n{label}\nscore {item.anomaly_score:.3f}", fontsize=6.5)
        axes[r, 0].set_title(title, loc="left", fontsize=8.5, pad=6, x=0)
    fig.suptitle(f"Primary test cohort errors at the frozen threshold {threshold:.4f} (raw pixels, each crop scaled to its own range)",
                 fontsize=8.5, x=0.01, ha="left")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return {"false_alerts": fa.image_id.tolist(), "missed_faults": miss.image_id.tolist()}


def write_reports(out: Path, release: dict, definitions: dict, metrics: dict, val: dict, run: dict, gallery: dict):
    p, s, x = metrics["primary"], metrics["secondary"], metrics["sensitivity"]
    rel = lambda name: (out / name).relative_to(ROOT).as_posix()
    small = sorted((lab, r["total"]) for lab, r in p["recall_by_label"].items() if r["small_count"])
    excl = definitions["sensitivity_exclusions"]
    lines = [
        f"# Final test evaluation - release {release['release_id']}", "",
        f"Model `{release['model_version']}`, threshold `{release['threshold_repr']}` (fixed at validation; flag = score >= threshold).",
        f"Scored once on {run['scored_utc']} ({run['n_scored']:,} images); every number below is derived from "
        f"`{rel('predictions.csv')}` (SHA-256 `{run['predictions_sha256'][:16]}…`).", "",
        "## Verification before scoring", "",
        f"* Weights SHA-256 `{release['weights_sha256']}` equals release.json and bundle.json.",
        f"* Split `{release['split_path']}` SHA-256 `{release['split_sha256']}` equals the hash recorded at freeze.",
        f"* Cohort IDs and definitions saved before scoring: `{rel('cohorts.csv')}`, `{rel('cohorts.json')}` "
        f"(cohorts.csv SHA-256 `{run['cohorts_csv_sha256'][:16]}…`, recorded in scoring_run.json).", "",
        "## Results", "",
        *headline_table(metrics, val), "",
        "Intervals are 95% Wilson intervals for proportions; they ignore any correlation between crops from the same "
        "array, so treat them as lower bounds on the real uncertainty. AP and ROC-AUC are threshold-free.", "",
        "## Recall by anomaly type at the frozen threshold", "",
        f"⚠ = fewer than {SMALL_N} cases; one crop moves recall by 1/n (0.07 for 15 cases, 0.33 for 3). In the primary cohort: "
        + ", ".join(f"{lab} {n}" for lab, n in small)
        + f". **Soiling has only {p['recall_by_label'].get('Soiling', {}).get('total', 0)} primary cases**, so its primary recall says almost nothing.", "",
        *recall_table(metrics), "",
        "## Cohorts", "",
        *[f"* **{name}** ({definitions['cohorts'][name]['n']:,} images, {definitions['cohorts'][name]['anomalies']:,} faults): "
          f"{definitions['cohorts'][name]['definition']}" for name in ("primary", "secondary", "sensitivity")],
        f"* Removed for the sensitivity cohort ({len(excl)}): "
        + ", ".join(f"#{e['image_id']} {e['original_label']} ({e['sensitivity_exclusion_reason']})" for e in excl) + ".", "",
        "## Historical overlap", "",
        "* Split v1 was used for EDA, feature design and the first baseline. "
        f"{s['n'] - p['n']:,} of the {s['n']:,} current test images were then in v1 train or validation, so the 52 features, "
        "the feature groups and the HGB candidate set were shaped partly on them. The secondary (all-test) result is "
        "therefore optimistic for those design decisions and is reported for completeness only.",
        "* Under split v2/v3 every current test image stayed in test: no released model was fitted on them and the threshold "
        "never saw them. The primary cohort was in test under every split and is the headline estimate.",
        f"* The sensitivity cohort additionally drops crops that a reviewer looked at in the near-duplicate galleries or that "
        f"may duplicate a training crop. Primary vs sensitivity differ by {abs(p['average_precision'] - x['average_precision']):.4f} AP "
        f"and {abs(p['recall'] - x['recall']):.3f} recall, so those links do not drive the result.", "",
        "## Error gallery (primary cohort)", "",
        f"![Primary errors]({Path(rel('error_gallery_primary.png')).name})", "",
        f"* Highest-scoring false alerts: {', '.join('#' + i for i in gallery['false_alerts'])}.",
        f"* Lowest-scoring missed faults: {', '.join('#' + i for i in gallery['missed_faults'])}.", "",
        "## Files", "",
        *[f"* `{rel(n)}`" for n in ("cohorts.csv", "cohorts.json", "predictions.csv", "scoring_run.json", "metrics.json",
                                     "model_card.md", "error_gallery_primary.png")], "",
    ]
    (out / "final_evaluation.md").write_text("\n".join(lines), encoding="utf-8")

    weak = sorted(((lab, r) for lab, r in p["recall_by_label"].items() if not r["small_count"]), key=lambda t: t[1]["recall"])[:3]
    card = [
        f"# Model card - {release['release_id']}", "",
        "| | |", "|---|---|",
        f"| Model version | `{release['model_version']}` |",
        "| Type | Histogram gradient boosting on 52 hand-crafted thermal features (`hgb_all`) |",
        "| Input | One grayscale thermal crop of a single PV module, 24 px wide × 40 px high. Landscape crops "
        "(40 px wide × 24 px high) are accepted and rotated to portrait for scoring; other sizes are rejected |",
        "| Output | Anomaly score 0-1 and a review flag (score >= threshold) |",
        f"| Threshold | `{release['threshold_repr']}`, chosen on validation: highest precision with fault recall >= 0.90 |",
        f"| Weights SHA-256 | `{release['weights_sha256']}` |",
        f"| Training data | Raptor Maps InfraredSolarModules (20,000 crops, 12 classes), split v3 `{release['split_sha256'][:8]}` |", "",
        "## Intended use", "",
        "Rank a batch of module crops so a technician reviews the most likely faults first; the flag marks crops worth a look. "
        "It is a triage aid: it does not name the fault type, judge severity, or replace an on-site inspection.", "",
        "## Test performance (one scoring, model and threshold fixed)", "",
        f"* **Primary cohort** ({p['n']} images never used in development, {p['anomalies']} faults): AP {p['average_precision']:.3f}, "
        f"ROC-AUC {p['roc_auc']:.3f}, {p[f'anomalies_in_top_{TOP_K}']}/{p['k']} faults in the top 20, precision {p['precision']:.3f}, "
        f"recall {p['recall']:.3f} ({fmt_ci(p['recall_ci95'], digits=2)}), {p['false_alerts_per_100_normal']:.1f} false alerts per 100 normal crops.",
        f"* Sensitivity cohort ({x['n']}): AP {x['average_precision']:.3f}, precision {x['precision']:.3f}, recall {x['recall']:.3f}.",
        f"* All current test ({s['n']:,}; partly seen during early design, optimistic): AP {s['average_precision']:.3f}, "
        f"precision {s['precision']:.3f}, recall {s['recall']:.3f}.",
        f"* Validation (where the threshold was set): precision {val['precision']:.3f}, recall {val['recall']:.3f}.",
        "* Weakest classes with at least 20 primary cases: " + ", ".join(
            f"{lab} {r['detected']}/{r['total']}" for lab, r in weak) + ". Classes with fewer than 20 primary cases: "
        + ", ".join(f"{lab} ({n})" for lab, n in small) + "; Soiling has only 3.", "",
        "## Limitations and claims that need a new inspection site", "",
        "* The benchmark is about half faults; real inspections have far fewer. Precision and false alerts per batch will be "
        "worse at field prevalence even if recall holds. Precision at a site's real prevalence needs that site's data.",
        "* All crops come from one public dataset with no site, camera, date or altitude metadata, and the test images are "
        "random members of the same pool. Nothing here shows the model works on a different plant, camera, flight height, "
        "season or module type. That claim, and whether the threshold still gives about 90% recall, needs a labelled "
        "sample from a new inspection site.",
        "* Crops are assumed to be already cut out to one module. Errors in an upstream detector are not covered.",
        "* Labels are the dataset's own and were not re-audited beyond the duplicate review: 8 label-conflict duplicates were "
        "excluded, 27 near-duplicate pairs are still pending review, and some high-scoring false alerts in the gallery may be "
        "mislabelled faults (not relabelled here).",
        "* Recall for rare classes (Diode-Multi, Hot-Spot-Multi, Soiling, Hot-Spot) rests on very few cases.", "",
        f"Full report: `{rel('final_evaluation.md')}`. Metrics: `{rel('metrics.json')}`.", "",
    ]
    (out / "model_card.md").write_text("\n".join(card), encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--release", type=Path, default=None, help="Release directory (default: LATEST.json).")
    parser.add_argument("--overlap", type=Path, default=ROOT / "reports/v3/test_overlap.csv")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args(argv)
    out = args.out.resolve()

    release = verify_release(args.release)
    print(f"Release {release['release_id']} verified: weights {release['weights_sha256'][:12]}, split {release['split_sha256'][:8]}")
    splits_csv, overlap_csv = ROOT / release["split_path"], args.overlap.resolve()
    cohorts = build_cohorts(splits_csv, overlap_csv)
    definitions = cohort_definitions(cohorts, splits_csv, overlap_csv)
    cohorts_sha = save_or_check_cohorts(cohorts, definitions, out)
    definitions = json.loads((out / "cohorts.json").read_text(encoding="utf-8"))
    print("Cohorts:", {k: v["n"] for k, v in definitions["cohorts"].items()})

    pred = score_once(release, cohorts, cohorts_sha, out)
    run = json.loads((out / "scoring_run.json").read_text(encoding="utf-8"))
    metrics = all_metrics(pred, release)
    val = validation_reference(ROOT / release["release_dir"])
    gallery = make_gallery(pred, cohorts, release["threshold"], out / "error_gallery_primary.png")
    (out / "metrics.json").write_text(json.dumps({"release": release, "scoring_run": run, "cohorts": metrics,
                                                  "validation_reference": val, "gallery": gallery}, indent=2), encoding="utf-8")
    write_reports(out, release, definitions, metrics, val, run, gallery)
    for name in COHORTS:
        m = metrics[name]
        print(f"{name:11s} n={m['n']:5d} AP={m['average_precision']:.4f} AUC={m['roc_auc']:.4f} top20={m['anomalies_in_top_20']} "
              f"TP={m['tp']} FP={m['fp']} TN={m['tn']} FN={m['fn']} P={m['precision']:.3f} R={m['recall']:.3f} "
              f"FA/100={m['false_alerts_per_100_normal']:.1f}")
    print(f"Reports in {out.relative_to(ROOT).as_posix()}")


if __name__ == "__main__":
    main()
