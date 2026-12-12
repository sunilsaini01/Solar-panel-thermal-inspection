"""Draw the README result figures from saved outputs (no training, no scoring).

    python scripts/readme_figures.py --out docs/images

Inputs (all committed):
  artifacts/baseline_v3/bundle.json and artifacts/cnn_e60_v3/bundle.json   validation AP per model
  artifacts/cnn_e60_v3/history.csv           CNN validation AP per epoch
  reports/v3/final_test/metrics.json         recall by anomaly type on the primary test cohort
Writes model_comparison.png, cnn_training.png and test_recall_by_type.png.
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
BLUE, GREY, LIGHT, INK, MUTED = "#2563eb", "#9ca3af", "#bfdbfe", "#1f2937", "#6b7280"

plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": MUTED, "xtick.color": MUTED,
    "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 10,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "figure.dpi": 150,
})


def validation_ap(bundle: str) -> float:
    meta = json.loads((ROOT / bundle / "bundle.json").read_text(encoding="utf-8"))
    v = meta["validation"]
    return float(v.get("average_precision", v.get("primary", {}).get("average_precision", float("nan"))))


def model_comparison(out: Path):
    meta = json.loads((ROOT / "artifacts/baseline_v3/bundle.json").read_text(encoding="utf-8"))
    cands = meta["all_candidates"]
    rows = [
        ("Single feature: contrast_max", cands["reference: contrast_max"]["average_precision"], False),
        ("Logistic regression, 52 features", cands["logreg_all"]["average_precision"], False),
        ("Compact CNN, 60 epochs", validation_ap("artifacts/cnn_e60_v3"), False),
        ("Gradient boosting, 52 features (selected)", cands["hgb_all"]["average_precision"], True),
    ]
    fig, ax = plt.subplots(figsize=(7.2, 2.5))
    for i, (name, ap, chosen) in enumerate(rows):
        ax.barh(i, ap, height=0.55, color=BLUE if chosen else GREY)
        ax.text(ap + 0.004, i, f"{ap:.3f}", va="center", color=INK, fontweight="bold" if chosen else "normal")
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.set_xlim(0.5, 1.0)
    ax.set_xlabel("Average precision on validation (3,992 crops, about half faults)")
    ax.set_title("Validation average precision by model (split v3)")
    ax.grid(axis="x", color="#e5e7eb", linewidth=0.8)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(out / "model_comparison.png")
    plt.close(fig)
    return rows


def cnn_training(out: Path):
    h = pd.read_csv(ROOT / "artifacts/cnn_e60_v3/history.csv")
    hgb = json.loads((ROOT / "artifacts/baseline_v3/bundle.json").read_text(encoding="utf-8"))["all_candidates"]["hgb_all"]["average_precision"]
    fig, ax = plt.subplots(figsize=(7.2, 2.6))
    ax.plot(h.epoch, h.val_ap, color=BLUE, linewidth=2)
    ax.axhline(hgb, color=GREY, linewidth=1.5, linestyle="--")
    ax.text(h.epoch.max(), hgb + 0.008, f"gradient boosting {hgb:.3f}", ha="right", color=MUTED)
    best = h.loc[h.val_ap.idxmax()]
    ax.plot(best.epoch, best.val_ap, "o", color=BLUE, markersize=6, markeredgecolor="white", markeredgewidth=1.5)
    ax.text(best.epoch, best.val_ap - 0.06, f"CNN best {best.val_ap:.3f} (epoch {int(best.epoch)})", ha="right", color=INK)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation AP")
    ax.set_ylim(0.6, 1.0)
    ax.set_title("Compact CNN: validation average precision per epoch")
    ax.grid(axis="y", color="#e5e7eb", linewidth=0.8)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(out / "cnn_training.png")
    plt.close(fig)
    return float(best.val_ap), int(best.epoch)


def test_recall(out: Path):
    m = json.loads((ROOT / "reports/v3/final_test/metrics.json").read_text(encoding="utf-8"))["cohorts"]["primary"]
    rows = sorted(m["recall_by_label"].items(), key=lambda kv: (kv[1]["recall"], kv[1]["total"]))
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    for i, (label, r) in enumerate(rows):
        small = r["small_count"]
        ax.barh(i, r["recall"], height=0.6, color=LIGHT if small else BLUE)
        ax.text(r["recall"] + 0.01, i, f"{r['detected']}/{r['total']}" + ("  small sample" if small else ""),
                va="center", color=MUTED if small else INK)
    ax.axvline(0.9, color=GREY, linewidth=1, linestyle="--")
    ax.text(0.905, -0.85, "90% recall target", ha="left", color=MUTED, fontsize=8)
    ax.set_yticks(range(len(rows)), [lab for lab, _ in rows])
    ax.set_xlim(0, 1.25)
    ax.set_ylim(-1.1, len(rows) - 0.5)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xlabel("Recall at the frozen threshold (faults flagged / faults of that type)")
    ax.set_title(f"Test recall by fault type: {m['n']} crops never used in development")
    fig.tight_layout()
    fig.savefig(out / "test_recall_by_type.png")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=ROOT / "docs/images")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rows = model_comparison(args.out)
    best = cnn_training(args.out)
    test_recall(args.out)
    print("model comparison:", [(n, round(a, 4)) for n, a, _ in rows])
    print("cnn best AP/epoch:", best)
    print("wrote", sorted(p.name for p in args.out.glob("*.png")))


if __name__ == "__main__":
    main()
