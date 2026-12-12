"""Freeze duplicate-aware train/validation/test splits from the audited manifest.

Steps (see plan.md, section 3A):
1. Keep one copy of each same-label exact duplicate (identical pixel hash); log the others.
2. Assign a group_id to every retained image. Each image is its own group unless an optional
   reviewed groups CSV (columns: image_id, group_id) joins visually verified near-duplicates.
3. Run StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed) on the original
   12-class label. Folds 0-2 -> train, fold 3 -> validation, fold 4 -> test (about 60/20/20).
4. Check for zero group or pixel-hash overlap between splits, write splits.csv and print counts.
"""

import argparse
import sys
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[1]
LABELS = {
    "Cell", "Cell-Multi", "Cracking", "Diode", "Diode-Multi", "Hot-Spot",
    "Hot-Spot-Multi", "No-Anomaly", "Offline-Module", "Shadowing", "Soiling",
    "Vegetation",
}
FOLD_TO_SPLIT = {0: "train", 1: "train", 2: "train", 3: "validation", 4: "test"}
SPLIT_ORDER = ["train", "validation", "test"]
OUT_FIELDS = ["image_id", "group_id", "original_label", "is_anomaly", "split", "pixel_sha256", "path"]


def fail(message, ids=()):
    ids = list(ids)
    detail = f" Affected IDs ({len(ids)}): {ids[:50]}" if ids else ""
    raise SystemExit(f"ERROR: {message}{detail}")


def load_manifest(path):
    manifest = pd.read_csv(path, dtype={"image_id": str, "pixel_sha256": str})
    missing = {"image_id", "original_label", "is_anomaly", "pixel_sha256", "path"} - set(manifest.columns)
    if missing:
        fail(f"Manifest is missing columns {sorted(missing)}.")
    if manifest.image_id.duplicated().any():
        fail("Manifest has repeated image IDs.", manifest.image_id[manifest.image_id.duplicated()])
    unknown = manifest[~manifest.original_label.isin(LABELS)]
    if len(unknown):
        fail("Manifest has unidentified labels.", unknown.image_id)
    expected = (manifest.original_label != "No-Anomaly").astype(int)
    if (manifest.is_anomaly != expected).any():
        fail("is_anomaly disagrees with original_label.", manifest.image_id[manifest.is_anomaly != expected])
    conflicts = manifest.groupby("pixel_sha256").original_label.nunique()
    conflicts = conflicts[conflicts > 1].index
    if len(conflicts):
        fail("Identical pixels with conflicting labels; rerun the audit.",
             manifest.image_id[manifest.pixel_sha256.isin(conflicts)])
    return manifest


def drop_exact_duplicates(manifest):
    # Keep the lowest numeric image ID so the choice is stable across runs.
    ordered = manifest.assign(_n=pd.to_numeric(manifest.image_id, errors="coerce")).sort_values(["_n", "image_id"])
    keep = ordered.drop_duplicates("pixel_sha256", keep="first")
    first_id = keep.set_index("pixel_sha256").image_id
    dropped = ordered[~ordered.image_id.isin(keep.image_id)].copy()
    log = pd.DataFrame({
        "image_id": dropped.image_id,
        "reason": "exact duplicate (same label) of image " + dropped.pixel_sha256.map(first_id),
    })
    return keep.drop(columns="_n"), log


def assign_groups(retained, groups_path):
    retained = retained.copy()
    retained["group_id"] = "img-" + retained.image_id
    if groups_path is None:
        return retained
    reviewed = pd.read_csv(groups_path, dtype=str)
    if not {"image_id", "group_id"} <= set(reviewed.columns):
        fail(f"{groups_path} needs image_id and group_id columns.")
    if reviewed.image_id.duplicated().any():
        fail("An image appears in more than one reviewed group.", reviewed.image_id[reviewed.image_id.duplicated()])
    unknown = set(reviewed.image_id) - set(retained.image_id)
    if unknown:
        fail("Reviewed groups name images that are not retained.", sorted(unknown))
    mapping = reviewed.set_index("image_id").group_id
    hit = retained.image_id.isin(mapping.index)
    retained.loc[hit, "group_id"] = "rev-" + retained.loc[hit, "image_id"].map(mapping)
    return retained


def make_splits(retained, seed):
    folds = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    retained = retained.reset_index(drop=True)
    retained["split"] = ""
    for fold, (_, index) in enumerate(folds.split(retained, retained.original_label, retained.group_id)):
        retained.loc[index, "split"] = FOLD_TO_SPLIT[fold]
    return retained


def check(splits):
    if (splits.split == "").any():
        fail("Some images received no split.", splits.image_id[splits.split == ""])
    for column in ("group_id", "pixel_sha256"):
        spread = splits.groupby(column).split.nunique()
        leaked = spread[spread > 1].index
        if len(leaked):
            fail(f"{column} shared between splits.", splits.image_id[splits[column].isin(leaked)])


def report(splits, dropped):
    print(f"Retained: {len(splits)} | Dropped exact duplicates: {len(dropped)} | Groups: {splits.group_id.nunique()}")
    table = pd.crosstab(splits.original_label, splits.split).reindex(columns=SPLIT_ORDER, fill_value=0)
    table.loc["TOTAL"] = table.sum()
    table["share_test"] = (table["test"] / table.sum(axis=1)).round(3)
    print(table.to_string())
    binary = pd.crosstab(splits.is_anomaly, splits.split).reindex(columns=SPLIT_ORDER, fill_value=0)
    binary.index = binary.index.map({0: "normal", 1: "anomaly"})
    print(binary.to_string())


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", type=Path, default=ROOT / "data/processed/manifest.csv")
    parser.add_argument("--out", type=Path, default=ROOT / "data/processed/splits.csv")
    parser.add_argument("--groups", type=Path, default=None,
                        help="Optional CSV of visually verified near-duplicate groups (image_id, group_id).")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    manifest = load_manifest(args.manifest)
    retained, dropped = drop_exact_duplicates(manifest)
    retained = assign_groups(retained, args.groups)
    splits = make_splits(retained, args.seed)
    check(splits)

    order = pd.to_numeric(splits.image_id, errors="coerce")
    splits = splits.assign(_n=order).sort_values(["_n", "image_id"]).drop(columns="_n")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    splits[OUT_FIELDS].to_csv(args.out, index=False)
    dropped.to_csv(args.out.with_name("split_exclusions.csv"), index=False)
    report(splits, dropped)
    print(f"Wrote {args.out} and {args.out.with_name('split_exclusions.csv')} (seed {args.seed})")


if __name__ == "__main__":
    sys.exit(main())
