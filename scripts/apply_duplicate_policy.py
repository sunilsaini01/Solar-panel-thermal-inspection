"""Apply the documented duplicate policy to the frozen split without reshuffling it (split v3).

Policy (decisions come only from data/reviewed/; nothing is decided here):
  1. Exact duplicates (identical pixels, same label): keep one copy (lowest image ID). These were
     already dropped when the base split was built; they are carried into the exclusion log.
  2. Confirmed near-duplicates with the same binary label: keep every member, in one partition and
     one CV fold (shared group_id). For group-level evaluation one representative per group is
     scored: the lowest numeric image ID (eval_representative = True).
  3. Confirmed near-duplicates whose binary labels conflict: publisher labels are kept, and every
     member is excluded from the revised training data and primary metrics pending adjudication.
  4. Uncertain pairs stay uncertain (not grouped). Validation/test images linked by an uncertain pair
     to a training image get uncertain_link_to_train = True for a sensitivity analysis.
  5. Optional: candidate pairs found on the current split that the review never saw (--unreviewed)
     are not decided; linked validation/test images get unreviewed_link_to_train = True.
Every retained image keeps its base train/validation/test assignment.

Outputs: <out-dir>/splits.csv, <out-dir>/policy.json and the versioned exclusion log (--log).
"""

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
LABELS = 12


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def pair_key(a, b):
    return tuple(sorted((a, b), key=lambda x: (len(x), x)))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", type=Path, default=ROOT / "data/processed/manifest.csv")
    parser.add_argument("--base-splits", type=Path, default=ROOT / "data/processed/splits.csv")
    parser.add_argument("--base-exclusions", type=Path, default=ROOT / "data/processed/split_exclusions.csv")
    parser.add_argument("--review", type=Path, default=ROOT / "data/reviewed/near_duplicate_review.csv")
    parser.add_argument("--groups", type=Path, default=ROOT / "data/reviewed/near_duplicate_groups.csv")
    parser.add_argument("--unreviewed", type=Path, default=None,
                        help="CSV of left_id,right_id candidate pairs not yet reviewed (flagged, not decided).")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "data/processed/split_v3")
    parser.add_argument("--log", type=Path, default=ROOT / "data/reviewed/exclusions_v3.csv")
    args = parser.parse_args()
    for name in ("manifest", "base_splits", "base_exclusions", "review", "groups", "unreviewed", "out_dir", "log"):
        if getattr(args, name) is not None:
            setattr(args, name, getattr(args, name).resolve())

    manifest = pd.read_csv(args.manifest, dtype={"image_id": str})
    base = pd.read_csv(args.base_splits, dtype={"image_id": str})
    exact = pd.read_csv(args.base_exclusions, dtype={"image_id": str})
    review = pd.read_csv(args.review, dtype={"left_id": str, "right_id": str})
    groups = pd.read_csv(args.groups, dtype=str)
    by_id = base.set_index("image_id")

    # Confirmed groups must match the review's confirmed pairs exactly.
    confirmed = review[review.decision == "confirmed"]
    pairs_from_review = {pair_key(a, b) for a, b in zip(confirmed.left_id, confirmed.right_id)}
    pairs_from_groups = {pair_key(*sorted(g.image_id)) for _, g in groups.groupby("group_id") if len(g) == 2}
    if pairs_from_review != pairs_from_groups or groups.groupby("group_id").size().max() != 2:
        raise SystemExit("near_duplicate_groups.csv does not match the confirmed pairs in the review.")
    missing = set(groups.image_id) - set(by_id.index)
    if missing:
        raise SystemExit(f"Reviewed images missing from the base split: {sorted(missing)}")

    log, conflict_ids = [], set()
    for gid, members in groups.groupby("group_id"):
        rows = by_id.loc[members.image_id]
        split_gid = rows.group_id.unique()
        if len(split_gid) != 1 or rows.split.nunique() != 1:
            raise SystemExit(f"Confirmed group {gid} is not a single group/partition in the base split.")
        if rows.is_anomaly.nunique() > 1:
            labels = " vs ".join(f"{i}={rows.loc[i, 'original_label']}" for i in rows.index)
            for image_id in rows.index:
                conflict_ids.add(image_id)
                log.append({"image_id": image_id, "group_id": split_gid[0], "original_label": rows.loc[image_id, "original_label"],
                            "base_split": rows.loc[image_id, "split"], "policy": "label_conflict",
                            "reason": f"Confirmed near-duplicate with conflicting binary labels ({labels}); "
                                      "publisher labels kept; excluded from training and primary metrics pending adjudication."})

    kept_of = exact.reason.str.extract(r"of image (\d+)")[0]
    manifest_by_id = manifest.set_index("image_id")
    for image_id, kept in zip(exact.image_id, kept_of):
        log.append({"image_id": image_id, "group_id": f"exact-{kept}", "original_label": manifest_by_id.loc[image_id, "original_label"],
                    "base_split": "", "policy": "exact_duplicate",
                    "reason": f"Exact duplicate (identical pixels, same label) of image {kept}; one copy kept."})
    log = pd.DataFrame(log)

    retained = base[~base.image_id.isin(conflict_ids)].copy()
    numeric = pd.to_numeric(retained.image_id)
    first = retained.assign(_n=numeric).sort_values("_n").groupby("group_id").image_id.transform("first")
    retained["eval_representative"] = retained.image_id == first.loc[retained.index]

    def links(pairs: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
        part = retained.set_index("image_id").split
        flag = pd.Series(False, index=retained.image_id)
        partners = pd.Series("", index=retained.image_id)
        for a, b in zip(pairs.left_id, pairs.right_id):
            if a not in part.index or b not in part.index:
                continue
            for x, y in ((a, b), (b, a)):
                partners[x] = ";".join(filter(None, [partners[x], f"{y}:{part[y]}"]))
                if part[x] != "train" and part[y] == "train":
                    flag[x] = True
        return flag.to_numpy(), partners.to_numpy()

    uncertain = review[review.decision == "uncertain"]
    retained["uncertain_link_to_train"], retained["uncertain_partners"] = links(uncertain)
    if args.unreviewed:
        pending = pd.read_csv(args.unreviewed, dtype={"left_id": str, "right_id": str})
        retained["unreviewed_link_to_train"], retained["unreviewed_partners"] = links(pending)
    else:
        retained["unreviewed_link_to_train"], retained["unreviewed_partners"] = False, ""

    # Checks: reconciliation, unchanged partitions, no crossing groups or pixel hashes, labels.
    assert len(retained) + len(log) == len(manifest), "counts do not reconcile with the manifest"
    assert set(retained.image_id).isdisjoint(log.image_id) and log.image_id.is_unique
    moved = retained.split.to_numpy() != by_id.loc[retained.image_id, "split"].to_numpy()
    assert not moved.any(), f"{moved.sum()} retained images changed partition"
    for column in ("group_id", "pixel_sha256"):
        assert (retained.groupby(column).split.nunique() == 1).all(), f"{column} crosses partitions"
    per_split = pd.crosstab(retained.original_label, retained.split)
    assert per_split.shape == (LABELS, 3) and (per_split > 0).all().all(), "a label is missing from a split"

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out = args.out_dir / "splits.csv"
    order = pd.to_numeric(retained.image_id)
    retained.assign(_n=order).sort_values("_n").drop(columns="_n").to_csv(out, index=False)
    args.log.parent.mkdir(parents=True, exist_ok=True)
    log.sort_values(["policy", "group_id", "image_id"]).to_csv(args.log, index=False)

    val = retained[retained.split == "validation"]
    summary = {
        "version": "split_v3", "base_splits": args.base_splits.relative_to(ROOT).as_posix(),
        "base_splits_sha256": sha256(args.base_splits), "splits_sha256": sha256(out),
        "exclusion_log": args.log.relative_to(ROOT).as_posix(), "exclusion_log_sha256": sha256(args.log),
        "manifest_rows": len(manifest), "retained": len(retained), "excluded": len(log),
        "excluded_by_policy": log.policy.value_counts().to_dict(),
        "label_conflict_ids_by_split": log[log.policy == "label_conflict"].groupby("base_split").image_id.apply(list).to_dict(),
        "split_sizes": retained.split.value_counts().to_dict(),
        "validation_primary": int(val.eval_representative.sum()),
        "validation_uncertain_link_to_train": int(val.uncertain_link_to_train.sum()),
        "validation_unreviewed_link_to_train": int(val.unreviewed_link_to_train.sum()),
        "test_uncertain_link_to_train": int(retained[(retained.split == "test")].uncertain_link_to_train.sum()),
        "multi_member_groups": retained.groupby("group_id").size().gt(1).sum().item(),
    }
    (args.out_dir / "policy.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
