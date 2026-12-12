"""Compare saved model bundles on the cohorts of one split's validation partition (no test data).

Each bundle's own validation_scores.csv is matched by image ID to the validation rows of --splits,
so models trained on earlier splits are compared on exactly the same images as the revised ones.
Cohorts follow src.train_baseline.validation_cohorts: primary (one representative per group,
label-conflict pairs absent), omit_uncertain, omit_uncertain_and_unreviewed.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.predict import file_sha256, versioned  # noqa: E402
from src.train_baseline import TOP_K, metrics, validation_cohorts  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--splits", type=Path, default=ROOT / "data/processed/split_v3/splits.csv")
    parser.add_argument("--bundles", nargs="+", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=ROOT / "reports/v3/comparison.md")
    args = parser.parse_args()
    args.splits, args.out = args.splits.resolve(), args.out.resolve()

    splits = pd.read_csv(args.splits, dtype={"image_id": str})
    val = splits[splits.split == "validation"].reset_index(drop=True)
    cohorts = validation_cohorts(val)
    y, ids, labels = val.is_anomaly.to_numpy(), pd.to_numeric(val.image_id).to_numpy(), val.original_label.to_numpy()

    rows, per_class, info = [], {}, []
    for path in args.bundles:
        path = path.resolve()
        meta = json.loads((path / "bundle.json").read_text(encoding="utf-8"))
        column = "cnn" if meta["model_type"] == "cnn" else meta["candidate"]
        saved = pd.read_csv(path / "validation_scores.csv", dtype={"image_id": str}).set_index("image_id")[column]
        missing = set(val.image_id) - set(saved.index)
        if missing:
            raise SystemExit(f"{path.name}: {len(missing)} validation images have no saved score")
        score = saved.loc[val.image_id].to_numpy()
        version = versioned(meta["model_version"], file_sha256(path / meta["model_file"]))
        name = path.relative_to(ROOT).as_posix()
        info.append({"bundle": name, "model_version": version, "trained_on_split": meta["data"]["splits_sha256"][:8],
                     "best_epoch": meta.get("training", {}).get("best_epoch", "")})
        for cohort, mask in cohorts.items():
            m = metrics(y[mask], score[mask], ids[mask], labels[mask])
            rows.append({"bundle": name, "cohort": cohort, "n": m["n"], "anomalies": int(y[mask].sum()),
                         "AP": m["average_precision"], "ROC-AUC": m["roc_auc"],
                         f"anomalies in top {TOP_K}": f"{m[f'hits_at_{TOP_K}']}/{m['k']}",
                         "2% scenario P@20": m["scenario_2pct_precision_at_20"]})
            if cohort == "primary":
                per_class[name] = m["auc_by_label_vs_normal"]

    table = pd.DataFrame(rows)
    primary = table[table.cohort == "primary"].set_index("bundle")
    effect = table.pivot(index="bundle", columns="cohort", values="AP")
    for c in effect.columns:
        if c != "primary":
            effect[f"AP change, {c}"] = effect[c] - effect["primary"]
    split_hash = hashlib.sha256(args.splits.read_bytes()).hexdigest()
    lines = [
        "# Validation comparison on the revised split", "",
        f"Split: `{args.splits.relative_to(ROOT).as_posix()}` (SHA-256 `{split_hash}`). Validation rows {len(val)}; "
        + ", ".join(f"{k} {int(v.sum())}" for k, v in cohorts.items()) + ". Test data not used.", "",
        "Scores come from each bundle's saved validation_scores.csv, matched by image ID. Bundles trained on split "
        "84d60a2b saw the two label-conflict training pairs that split v3 removes; their validation images are the same.", "",
        "## Bundles", "", pd.DataFrame(info).to_markdown(index=False), "",
        "## Primary cohort", "", primary.drop(columns="cohort").to_markdown(floatfmt=".4f"), "",
        "## Effect of omitting linked validation images (AP)", "", effect.to_markdown(floatfmt=".4f"), "",
        "## All cohorts", "", table.to_markdown(index=False, floatfmt=".4f"), "",
        "## ROC-AUC per anomaly label vs No-Anomaly (primary cohort)", "",
        pd.DataFrame(per_class).to_markdown(floatfmt=".3f"), "",
    ]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines[:20]))


if __name__ == "__main__":
    main()
