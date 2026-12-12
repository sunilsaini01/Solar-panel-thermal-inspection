"""List the closest cross-partition image pairs and render side-by-side galleries for manual review.

For every image in one partition, find its nearest neighbour in another partition by pixel RMS
distance on raw grey levels (0-255) and on per-image robust-normalised crops (removes brightness
offsets). The closest pairs of each kind are written to candidates.csv and drawn as galleries:
left crop, right crop (shared grey scale) and |difference| x 8.

Review the galleries, then record decisions (confirmed / distinct / uncertain) in
data/reviewed/near_duplicate_review.csv. Confirmed pairs become groups for make_splits.py --groups.
"""

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.preprocess import normalize  # noqa: E402

PAIRS = [("validation", "train"), ("test", "train"), ("test", "validation")]


def nearest(a, b, chunk=2000):
    a2, b2 = (a * a).sum(1)[:, None], (b * b).sum(1)[None, :]
    dist, arg = np.empty(len(a)), np.empty(len(a), int)
    for i in range(0, len(a), chunk):
        d = a2[i:i + chunk] + b2 - 2 * a[i:i + chunk] @ b.T
        arg[i:i + chunk] = d.argmin(1)
        dist[i:i + chunk] = np.sqrt(np.maximum(d.min(1), 0) / a.shape[1])
    return dist, arg


def global_scan(raw, ids, limit, chunk=2000):
    """Every pair in the whole dataset (any partitions, including within one) with raw RMS < limit."""
    norms = (raw * raw).sum(1)
    pairs = []
    for start in range(0, len(raw), chunk):
        d = norms[start:start + chunk, None] + norms[None, :] - 2 * raw[start:start + chunk] @ raw.T
        d = np.sqrt(np.maximum(d, 0) / raw.shape[1])
        for i, j in zip(*np.nonzero(d < limit)):
            if i + start < j:
                pairs.append({"left_id": ids[i + start], "right_id": ids[j], "partitions": "", "selected_by": "global_scan"})
    return pairs


def candidates(data, per_kind, must_include, identical_rms):
    images = data["images"]
    raw = images.reshape(len(images), -1).astype(np.float32) * 255
    rob = normalize(images, "robust").reshape(len(images), -1)
    split, ids, labels = data["split"], data["image_id"], data["label"]
    rows = []
    for metric, matrix in (("raw_rms", raw), ("robust_rms", rob)):
        for left, right in PAIRS:
            ia, ib = np.flatnonzero(split == left), np.flatnonzero(split == right)
            dist, arg = nearest(matrix[ia], matrix[ib])
            for k in np.argsort(dist)[:per_kind]:
                rows.append({"left_id": ids[ia[k]], "right_id": ids[ib[arg[k]]], "partitions": f"{left}-{right}",
                             "selected_by": metric})
    rows += global_scan(raw, ids, identical_rms)
    for a, b in must_include:
        if a in set(ids) and b in set(ids):
            rows.append({"left_id": a, "right_id": b, "partitions": "", "selected_by": "requested"})
    table = pd.DataFrame(rows)
    index = pd.Series(np.arange(len(ids)), index=ids)
    ia, ib = index[table.left_id].to_numpy(), index[table.right_id].to_numpy()
    table["partitions"] = [f"{split[i]}-{split[j]}" for i, j in zip(ia, ib)]
    table["left_label"], table["right_label"] = labels[ia], labels[ib]
    table["raw_rms"] = np.sqrt(((raw[ia] - raw[ib]) ** 2).mean(1)).round(3)
    table["robust_rms"] = np.sqrt(((rob[ia] - rob[ib]) ** 2).mean(1)).round(4)
    table["max_abs_diff"] = np.abs(raw[ia] - raw[ib]).max(1).round(1)
    table["same_label"] = table.left_label == table.right_label
    key = table[["left_id", "right_id"]].apply(lambda r: tuple(sorted(r)), axis=1)
    table = table.assign(_key=key).groupby("_key", as_index=False).agg(
        {**{c: "first" for c in table.columns if c not in ("_key", "selected_by")},
         "selected_by": lambda s: "+".join(sorted(set(s)))}).drop(columns="_key")
    return table.sort_values("raw_rms").reset_index(drop=True)


def gallery(table, data, out, title, per_page=12):
    index = pd.Series(np.arange(len(data["image_id"])), index=data["image_id"])
    pages = []
    for page, start in enumerate(range(0, len(table), per_page)):
        chunk = table.iloc[start:start + per_page]
        cols = 4
        rows = int(np.ceil(len(chunk) / cols))
        fig, axes = plt.subplots(rows, cols * 3, figsize=(cols * 3 * 0.75, rows * 1.75))
        axes = np.atleast_2d(axes)
        for ax in axes.flat:
            ax.set_xticks([]), ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
        for n, row in enumerate(chunk.itertuples()):
            r, c = divmod(n, cols)
            a, b = data["images"][index[row.left_id]], data["images"][index[row.right_id]]
            lo, hi = min(a.min(), b.min()), max(a.max(), b.max())
            axes[r, c * 3].imshow(a, cmap="gray", vmin=lo, vmax=hi, interpolation="nearest")
            axes[r, c * 3 + 1].imshow(b, cmap="gray", vmin=lo, vmax=hi, interpolation="nearest")
            axes[r, c * 3 + 2].imshow(np.abs(a - b), cmap="magma", vmin=0, vmax=0.125, interpolation="nearest")
            axes[r, c * 3].set_title(f"{row.left_id}\n{row.left_label[:12]}", fontsize=6)
            axes[r, c * 3 + 1].set_title(f"{row.right_id}\n{row.right_label[:12]}", fontsize=6)
            axes[r, c * 3 + 2].set_title(f"#{start + n} {row.partitions[:3]}-{row.partitions.split('-')[1][:3]}\n"
                                         f"rms {row.raw_rms:.2f}", fontsize=6)
        fig.suptitle(f"{title} (page {page + 1}); third panel = |difference|, white = 0.125+", fontsize=8,
                     x=0.01, ha="left")
        fig.tight_layout()
        name = f"{out.stem}_{page + 1}.png"
        fig.savefig(out.parent / name, dpi=130)
        plt.close(fig)
        pages.append(name)
    return pages


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cache", type=Path, default=ROOT / "data/processed/images.npz")
    parser.add_argument("--out", type=Path, default=ROOT / "reports/near_duplicates")
    parser.add_argument("--per-kind", type=int, default=12, help="Closest pairs per metric and partition pair.")
    parser.add_argument("--include", nargs="*", default=["13040:13039"], help="Extra pairs as ID:ID.")
    parser.add_argument("--identical-rms", type=float, default=1.2,
                        help="Whole-dataset scan: also list every pair below this raw RMS (0-255 scale).")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    data = np.load(args.cache, allow_pickle=True)
    must = [tuple(p.split(":")) for p in args.include]
    table = candidates(data, args.per_kind, must, args.identical_rms)
    table.to_csv(args.out / "candidates.csv", index=False)
    tv = table[table.partitions.isin(["validation-train", "train-validation"])]
    other = table[~table.index.isin(tv.index)]
    pages = gallery(tv, data, args.out / "train_validation.png", "Closest train/validation pairs")
    pages += gallery(other, data, args.out / "with_test.png", "Closest pairs involving test or within one partition")
    print(f"{len(table)} candidate pairs -> {args.out / 'candidates.csv'}; galleries: {', '.join(pages)}")


if __name__ == "__main__":
    main()
