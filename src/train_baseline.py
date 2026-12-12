"""Train the classical baseline on the frozen training split and rank the validation split.

Candidates (all use the same src.features extraction):
  logreg_all          StandardScaler + LogisticRegression on all 52 features (plan.md 3B)
  logreg_no_absolute  same, without absolute-brightness features (possible capture artefact)
  hgb_all             HistGradientBoostingClassifier on all features (non-linear check)
  hgb_no_absolute     same, without absolute-brightness features

Hyperparameters are chosen by 5-fold StratifiedGroupKFold CV inside the training split, so
reviewed near-duplicate groups (splits.csv group_id) never straddle a training and a CV fold. Candidates are then compared
on validation; the test split is never loaded here. The selected candidate is saved as a bundle:

  artifacts/baseline/model.joblib       fitted scikit-learn estimator
  artifacts/baseline/bundle.json        features, preprocessing, positive label, versions, metrics
  artifacts/baseline/validation_scores.csv   ranked validation scores for every candidate
  reports/baseline_validation.md        comparison table vs random and contrast-only ranking

No review threshold is stored yet: it is chosen later by src.evaluate on validation data.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .features import FEATURE_GROUPS, FEATURE_NAMES, FEATURES_VERSION, extract_many, select
from .predict import file_sha256, versioned
from .preprocess import PREPROCESS_VERSION, PreprocessConfig, load_many

ROOT = Path(__file__).resolve().parents[1]
POSITIVE_LABEL = 1  # is_anomaly == 1, i.e. original_label != "No-Anomaly"
TOP_K = 20
SCENARIO_PREVALENCE = 0.02
SCENARIO_DRAWS = 500


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def candidates(seed: int) -> dict:
    logreg = Pipeline([("scale", StandardScaler()),
                       ("model", LogisticRegression(max_iter=5000, random_state=seed))])
    logreg_grid = {"model__C": [0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0]}
    hgb = HistGradientBoostingClassifier(random_state=seed, early_stopping=False)
    hgb_grid = {"learning_rate": [0.05, 0.1], "max_iter": [400, 800], "max_leaf_nodes": [31, 63],
                "l2_regularization": [0.0, 1.0]}
    return {
        "logreg_all": (logreg, logreg_grid, list(FEATURE_NAMES)),
        "logreg_no_absolute": (logreg, logreg_grid, select()),
        "hgb_all": (hgb, hgb_grid, list(FEATURE_NAMES)),
        "hgb_no_absolute": (hgb, hgb_grid, select()),
    }


def precision_at_k(y: np.ndarray, score: np.ndarray, ids: np.ndarray, k: int = TOP_K) -> tuple[int, int]:
    """Hits among the top k, ranking by score descending and breaking ties by image ID."""
    order = np.lexsort((ids, -score))[:k]
    return int(y[order].sum()), len(order)


def scenario_precision(y, score, ids, prevalence=SCENARIO_PREVALENCE, draws=SCENARIO_DRAWS, seed=0):
    """Precision@k in pools of every normal crop plus anomalies resampled to the target prevalence.

    A what-if for field batches, which have far fewer anomalies than this 50/50 benchmark."""
    rng = np.random.default_rng(seed)
    normal, anomaly = np.flatnonzero(y == 0), np.flatnonzero(y == 1)
    n_anom = max(1, round(prevalence * len(normal) / (1 - prevalence)))
    hits = []
    for _ in range(draws):
        pool = np.r_[normal, rng.choice(anomaly, n_anom, replace=False)]
        h, k = precision_at_k(y[pool], score[pool], ids[pool])
        hits.append(h / k)
    return float(np.mean(hits)), float(np.percentile(hits, 5)), float(np.percentile(hits, 95)), n_anom


def metrics(y, score, ids, labels) -> dict:
    hits, k = precision_at_k(y, score, ids)
    mean, low, high, n_anom = scenario_precision(y, score, ids)
    normal = labels == "No-Anomaly"
    per_class = {}
    for cls in sorted(set(labels) - {"No-Anomaly"}):
        sel = labels == cls
        per_class[cls] = float(roc_auc_score(np.r_[np.zeros(normal.sum()), np.ones(sel.sum())],
                                             np.r_[score[normal], score[sel]]))
    return {"average_precision": float(average_precision_score(y, score)), "roc_auc": float(roc_auc_score(y, score)),
            f"precision_at_{TOP_K}": hits / k, f"hits_at_{TOP_K}": hits, "k": k,
            "anomaly_fraction": float(y.mean()), "n": int(len(y)),
            f"scenario_{int(SCENARIO_PREVALENCE * 100)}pct_precision_at_{TOP_K}": mean,
            "scenario_p05": low, "scenario_p95": high, "scenario_anomalies_per_pool": n_anom,
            "auc_by_label_vs_normal": per_class}


COHORT_COLUMNS = {"omit_uncertain": ["uncertain_link_to_train"],
                  "omit_uncertain_and_unreviewed": ["uncertain_link_to_train", "unreviewed_link_to_train"]}


def validation_cohorts(val_rows: pd.DataFrame) -> dict[str, np.ndarray]:
    """Boolean masks over validation rows.

    primary: one representative per group (eval_representative, default all rows); excluded images
             are already absent from the split. Sensitivity cohorts drop validation images linked to a
             training image by an uncertain (and optionally an unreviewed) near-duplicate pair.
    """
    primary = val_rows.get("eval_representative", pd.Series(True, index=val_rows.index)).astype(bool).to_numpy()
    cohorts = {"primary": primary}
    for name, columns in COHORT_COLUMNS.items():
        if all(c in val_rows for c in columns):
            linked = np.logical_or.reduce([val_rows[c].astype(bool).to_numpy() for c in columns])
            cohorts[name] = primary & ~linked
    return cohorts


def cohort_metrics(y, score, ids, labels, cohorts) -> dict:
    """Full metrics on the primary cohort plus a summary for every cohort."""
    p = cohorts["primary"]
    main = metrics(y[p], score[p], ids[p], labels[p])
    main["cohorts"] = {}
    for name, mask in cohorts.items():
        m = main if name == "primary" else metrics(y[mask], score[mask], ids[mask], labels[mask])
        main["cohorts"][name] = {"n": m["n"], "n_anomaly": int(y[mask].sum()), "average_precision": m["average_precision"],
                                 "roc_auc": m["roc_auc"], f"hits_at_{TOP_K}": m[f"hits_at_{TOP_K}"],
                                 "dropped_from_validation": int(len(mask) - mask.sum())}
    return main


def cohort_table(results) -> str:
    rows = []
    for name, m in results:
        for cohort, c in m.get("cohorts", {}).items():
            rows.append({"model": name, "cohort": cohort, "n": c["n"], "anomalies": c["n_anomaly"],
                         "AP": c["average_precision"], "ROC-AUC": c["roc_auc"], f"top {TOP_K}": c[f"hits_at_{TOP_K}"]})
    return pd.DataFrame(rows).to_markdown(index=False, floatfmt=".4f") if rows else "No cohort information."


def load_split_features(splits_csv: Path, cache: Path):
    splits = pd.read_csv(splits_csv, dtype={"image_id": str})
    if cache.exists():
        data = np.load(cache, allow_pickle=True)
        if list(data["image_id"]) != list(splits.image_id):
            raise SystemExit(f"{cache} is out of date with {splits_csv}. Rerun: python -m src.preprocess")
        images = data["images"]
    else:
        images = load_many(splits.path, ROOT)
    features = pd.DataFrame(extract_many(images), columns=FEATURE_NAMES)
    return splits, features


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--splits", type=Path, default=ROOT / "data/processed/splits.csv")
    parser.add_argument("--cache", type=Path, default=ROOT / "data/processed/images.npz")
    parser.add_argument("--out", type=Path, default=ROOT / "artifacts/baseline")
    parser.add_argument("--report", type=Path, default=ROOT / "reports/baseline_validation.md")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    for name in ("splits", "cache", "out", "report"):
        setattr(args, name, getattr(args, name).resolve())

    splits, features = load_split_features(args.splits, args.cache)
    train, val = (splits.split == "train").to_numpy(), (splits.split == "validation").to_numpy()
    y = splits.is_anomaly.to_numpy()
    ids = splits.image_id.to_numpy()
    numeric_ids = pd.to_numeric(splits.image_id).to_numpy()
    labels = splits.original_label.to_numpy()
    cohorts = validation_cohorts(splits[val].reset_index(drop=True))
    print(f"Train {train.sum()} | validation {val.sum()} | "
          + " | ".join(f"{k} {v.sum()}" for k, v in cohorts.items()) + " | test not loaded")

    groups = splits.group_id.to_numpy()
    folds = StratifiedGroupKFold(5, shuffle=True, random_state=args.seed)
    results, fitted, val_scores = [], {}, pd.DataFrame({"image_id": ids[val], "original_label": labels[val],
                                                        "is_anomaly": y[val]})
    for name, (estimator, grid, cols) in candidates(args.seed).items():
        start = time.perf_counter()
        search = GridSearchCV(estimator, grid, scoring="average_precision", cv=folds, n_jobs=-1, refit=True)
        search.fit(features.loc[train, cols], y[train], groups=groups[train])
        score = search.predict_proba(features.loc[val, cols])[:, list(search.classes_).index(POSITIVE_LABEL)]
        m = cohort_metrics(y[val], score, numeric_ids[val], labels[val], cohorts)
        m.update({"cv_average_precision": float(search.best_score_), "best_params": search.best_params_,
                  "n_features": len(cols), "fit_seconds": round(time.perf_counter() - start, 1)})
        results.append((name, m))
        fitted[name] = (search.best_estimator_, cols)
        val_scores[name] = score
        print(f"{name:20s} CV AP {search.best_score_:.4f} | val AP {m['average_precision']:.4f} "
              f"| P@20 {m['hits_at_20']}/20 | 2% scenario P@20 {m['scenario_2pct_precision_at_20']:.3f} "
              f"| {search.best_params_}")

    # References on the same validation rows.
    rng = np.random.default_rng(args.seed)
    references = {"random": rng.random(val.sum()), "contrast_p95": features.loc[val, "contrast_p95"].to_numpy(),
                  "contrast_max": features.loc[val, "contrast_max"].to_numpy()}
    for name, score in references.items():
        results.append((f"reference: {name}", cohort_metrics(y[val], score, numeric_ids[val], labels[val], cohorts)))

    # Pick the candidate with the best validation AP; prefer the simpler logistic model unless the
    # gain exceeds 0.005 AP (plan.md: prefer simpler when extra complexity gives no meaningful benefit).
    model_rows = {n: m for n, m in results if not n.startswith("reference")}
    best = max(model_rows, key=lambda n: model_rows[n]["average_precision"])
    simple = max((n for n in model_rows if n.startswith("logreg")), key=lambda n: model_rows[n]["average_precision"])
    if model_rows[best]["average_precision"] - model_rows[simple]["average_precision"] <= 0.005:
        best = simple
    estimator, cols = fitted[best]

    args.out.mkdir(parents=True, exist_ok=True)
    joblib.dump(estimator, args.out / "model.joblib")
    PreprocessConfig().save(args.out / "preprocess.json")
    for name, mask in cohorts.items():
        val_scores[f"in_{name}"] = mask
    weights_sha = file_sha256(args.out / "model.joblib")
    val_scores.sort_values(best, ascending=False, kind="stable").to_csv(args.out / "validation_scores.csv",
                                                                         index=False, float_format="%.6f")
    bundle = {
        "model_type": "baseline", "candidate": best, "model_file": "model.joblib",
        "model_version": versioned(f"baseline-{best}-{datetime.now(timezone.utc):%Y%m%d}-split{sha256(args.splits)[:8]}",
                                   weights_sha),
        "weights_sha256": weights_sha,
        "features": cols, "features_version": FEATURES_VERSION, "feature_groups": FEATURE_GROUPS,
        "preprocess": json.loads((args.out / "preprocess.json").read_text()), "preprocess_version": PREPROCESS_VERSION,
        "positive_label": POSITIVE_LABEL, "positive_meaning": "original_label != 'No-Anomaly'",
        "score": "predict_proba of the anomaly class (a ranking signal, not a calibrated probability)",
        "threshold": None, "seed": args.seed,
        "data": {"splits_csv": args.splits.relative_to(ROOT).as_posix() if args.splits.is_relative_to(ROOT) else str(args.splits),
                 "splits_sha256": sha256(args.splits),
                 "n_train": int(train.sum()), "n_validation": int(val.sum()),
                 "n_validation_primary": int(cohorts["primary"].sum()),
                 "n_groups_train": int(pd.Series(groups[train]).nunique()),
                 "cv": "StratifiedGroupKFold(n_splits=5, shuffle=True) on is_anomaly, grouped by group_id"},
        "validation": dict(results)[best], "all_candidates": dict(results),
        "environment": {"python": platform.python_version(), "sklearn": sklearn.__version__,
                        "numpy": np.__version__, "platform": platform.platform()},
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    (args.out / "bundle.json").write_text(json.dumps(bundle, indent=2, default=str), encoding="utf-8")

    write_report(args.report, results, best, val_scores, labels[val][cohorts["primary"]])
    print(f"Selected {best}; saved bundle to {args.out} and report to {args.report}")


def write_report(path: Path, results, best, val_scores, val_labels):
    rows = []
    for name, m in results:
        rows.append({"model": name + (" (selected)" if name == best else ""),
                     "val AP": m["average_precision"], "val ROC-AUC": m["roc_auc"],
                     "P@20": f"{m['hits_at_20']}/{m['k']}",
                     "2% scenario P@20 (p05-p95)": f"{m['scenario_2pct_precision_at_20']:.2f} "
                                                   f"({m['scenario_p05']:.2f}-{m['scenario_p95']:.2f})",
                     "train CV AP": m.get("cv_average_precision", np.nan)})
    table = pd.DataFrame(rows).set_index("model")
    per_class = pd.DataFrame({n: m["auc_by_label_vs_normal"] for n, m in results if not n.startswith("reference: random")})
    counts = pd.Series(val_labels).value_counts()
    per_class.insert(0, "n (val)", counts.reindex(per_class.index).astype(int))
    best_m = dict(results)[best]
    lines = [
        "# Baseline - validation results", "",
        f"Validation: {best_m['n']} crops, anomaly fraction {best_m['anomaly_fraction']:.3f}. Test split not used.",
        "Hyperparameters were chosen by 5-fold grouped CV on the training split; candidates are compared here on validation.", "",
        "P@20 ranks by score descending, ties broken by image ID. Because validation is about 50% anomalous, "
        "even random ranking gets about 10/20, so P@20 saturates here.",
        f"The **2% scenario** keeps every normal validation crop and resamples {best_m['scenario_anomalies_per_pool']} "
        f"anomalies per pool ({SCENARIO_DRAWS} draws). It is a what-if for field-like prevalence, not a measured field result.", "",
        table.to_markdown(floatfmt=".3f"), "",
        "## ROC-AUC per anomaly label vs No-Anomaly (validation)", "", per_class.to_markdown(floatfmt=".3f"), "",
        "## Validation cohorts", "",
        "primary = one representative per reviewed group; label-conflict pairs are excluded from the split. "
        "Sensitivity cohorts drop validation images linked to a training image by an uncertain (and unreviewed) "
        "near-duplicate pair.", "",
        cohort_table([(n, m) for n, m in results if n == best or n.startswith("reference: contrast")]), "",
        f"## Top 20 validation crops for {best} (primary cohort)", "",
        val_scores[val_scores["in_primary"]].sort_values(best, ascending=False, kind="stable").head(20)
        [["image_id", "original_label", best]].to_markdown(index=False, floatfmt=".4f"), "",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
