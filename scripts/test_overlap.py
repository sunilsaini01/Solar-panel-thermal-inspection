"""Document how the current test partition overlaps with historical development sets (no scoring).

Historical splits and what each partition was used for:
  split v1 (9b4743b6, artifacts/baseline_split_v1/splits_v1.csv)
      train      -> EDA and feature design, feature-family CV, v1 baseline fitting and CV
      validation -> v1 baseline candidate comparison, HGB grid widening, model selection
      test       -> not scored; some crops viewed in the near-duplicate review galleries
  split v2 (84d60a2b, data/processed/splits.csv)
      train / validation -> v2 baseline, CNN (20 and 60 epochs) training and checkpoint selection
      test       -> not scored
  split v3 (exclusions applied to v2 without reshuffling) -> current test partition

Writes <out>.md and <out>.csv (one row per current test image with its v1/v2 partitions).
"""

import argparse
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--v1", type=Path, default=ROOT / "artifacts/baseline_split_v1/splits_v1.csv")
    parser.add_argument("--v2", type=Path, default=ROOT / "data/processed/splits.csv")
    parser.add_argument("--current", type=Path, default=ROOT / "data/processed/split_v3/splits.csv")
    parser.add_argument("--review", type=Path, default=ROOT / "data/reviewed/near_duplicate_review.csv")
    parser.add_argument("--out", type=Path, default=ROOT / "reports/v3/test_overlap")
    args = parser.parse_args()

    read = lambda p: pd.read_csv(p, dtype={"image_id": str}).set_index("image_id")
    v1, v2, cur = read(args.v1), read(args.v2), read(args.current)
    test = cur[cur.split == "test"].copy()
    test["v1_split"] = v1.split.reindex(test.index)
    test["v2_split"] = v2.split.reindex(test.index)
    review = pd.read_csv(args.review, dtype={"left_id": str, "right_id": str})
    viewed = set(review.left_id) | set(review.right_id)
    test["viewed_in_review_gallery"] = test.index.isin(viewed)
    test["never_in_development"] = (test.v1_split == "test") & (test.v2_split == "test")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    cols = ["original_label", "is_anomaly", "v1_split", "v2_split", "never_in_development", "viewed_in_review_gallery",
            "uncertain_link_to_train", "unreviewed_link_to_train"]
    test[cols].to_csv(args.out.with_suffix(".csv"))

    by_v1 = test.v1_split.value_counts().reindex(["train", "validation", "test"]).fillna(0).astype(int)
    clean = test[test.never_in_development]
    per_class = pd.DataFrame({"current test": test.original_label.value_counts(),
                              "never in development": clean.original_label.value_counts()}).fillna(0).astype(int)
    lines = [
        "# Current test set: overlap with historical development sets", "",
        f"Current test partition: {len(test):,} images (split v3). No test image has been scored by any model.", "",
        "| Where the current test images were in split v1 | images | share | v1 use |",
        "|---|---|---|---|",
        f"| train | {by_v1['train']:,} | {by_v1['train'] / len(test):.1%} | EDA, feature design, v1 baseline fitting |",
        f"| validation | {by_v1['validation']:,} | {by_v1['validation'] / len(test):.1%} | v1 model comparison and selection |",
        f"| test | {by_v1['test']:,} | {by_v1['test'] / len(test):.1%} | not scored |", "",
        f"In split v2 every current test image was already in test ({(test.v2_split == 'test').sum():,} of {len(test):,}); "
        "v2 models (baseline, CNN 20/60 epochs) never trained or selected on them.", "",
        f"**Never in any development set:** {len(clean):,} images ({clean.is_anomaly.sum():,} anomalous, "
        f"{(clean.is_anomaly == 0).sum():,} normal).",
        f"Test images shown in near-duplicate review galleries: {int(test.viewed_in_review_gallery.sum())} "
        f"(of which {int(clean.viewed_in_review_gallery.sum())} are in the never-in-development subset).",
        f"Test images with uncertain / unreviewed links to training images: {int(test.uncertain_link_to_train.sum())} / "
        f"{int(test.unreviewed_link_to_train.sum())}.", "",
        "## Implication for the final evaluation", "",
        "* The hand-crafted features, the feature version and the baseline candidate set were designed while "
        f"{by_v1['train'] + by_v1['validation']:,} of today's test images sat in v1 train or validation. A full-test score "
        "is therefore optimistic for anything decided in that phase.",
        "* Plan to report the frozen release on (a) the full current test set and (b) the never-in-development subset, "
        "with the class counts below, and treat (b) as the cleaner estimate. Rare classes are small in (b).",
        "* Evaluate once, after model and threshold selection on validation are frozen.", "",
        "## Class counts", "", per_class.to_markdown(), "",
        f"Per-image detail: `{args.out.with_suffix('.csv').relative_to(ROOT).as_posix()}`.", "",
    ]
    args.out.with_suffix(".md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines[:16]))


if __name__ == "__main__":
    main()
