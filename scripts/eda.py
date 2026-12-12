"""Exploratory data analysis on the TRAINING split only (validation and test stay unseen).

Inputs : data/processed/images.npz (python -m src.preprocess)
         data/processed/features.csv (python -m src.features)
Outputs: reports/eda/*.png and reports/eda/eda_report.md
"""

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.features import FEATURE_GROUPS, FEATURE_NAMES  # noqa: E402
from src.preprocess import normalize  # noqa: E402

NORMAL, ANOMALY = "#257de0", "#f47230"  # categorical slots 1 and 2 of the validated palette
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
DIVERGING = LinearSegmentedColormap.from_list("cool_warm", ["#1757ac", "#84b9f3", "#efefef", "#f6a57c", "#c4501a"])
ABSOLUTE = set(FEATURE_GROUPS["absolute"])

plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK2, "xtick.color": INK2,
    "ytick.color": INK2, "axes.titlesize": 10, "axes.titlecolor": INK, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": False, "figure.dpi": 110, "savefig.bbox": "tight",
})


def save(fig, out, name):
    fig.savefig(out / name)
    plt.close(fig)
    return name


def class_counts(labels, out):
    counts = labels.value_counts().sort_values()
    fig, ax = plt.subplots(figsize=(6, 3.6))
    colors = [NORMAL if c == "No-Anomaly" else ANOMALY for c in counts.index]
    ax.barh(counts.index, counts.values, color=colors, height=0.7)
    for y, v in enumerate(counts.values):
        ax.text(v + 60, y, f"{v:,}", va="center", color=INK, fontsize=8)
    ax.set_xlabel("Training images")
    ax.set_title("Training images per original label (blue = normal, orange = anomaly)", loc="left")
    ax.xaxis.grid(True, color=GRID)
    ax.set_axisbelow(True)
    return save(fig, out, "class_counts.png")


def example_grid(images, labels, out, per_class=8, seed=0):
    rng = np.random.default_rng(seed)
    classes = sorted(labels.unique())
    fig, axes = plt.subplots(len(classes), per_class, figsize=(per_class * 0.55, len(classes) * 0.95))
    for r, cls in enumerate(classes):
        idx = rng.choice(np.flatnonzero(labels.to_numpy() == cls), per_class, replace=False)
        for c, i in enumerate(idx):
            ax = axes[r, c]
            ax.imshow(images[i], cmap="gray", vmin=0, vmax=1, interpolation="nearest")
            ax.set_xticks([]), ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
        axes[r, 0].set_ylabel(cls, rotation=0, ha="right", va="center", fontsize=8, color=INK)
    fig.suptitle("Random training crops per label (raw grey levels, 0-1)", x=0.1, ha="left", color=INK, fontsize=10)
    return save(fig, out, "examples_grid.png")


def mean_images(images, labels, out):
    robust = normalize(images, "robust")
    classes = sorted(labels.unique())
    base = robust[labels.to_numpy() == "No-Anomaly"].mean(0)
    fig, axes = plt.subplots(2, len(classes), figsize=(len(classes) * 0.8, 3.6))
    diffs = {c: robust[labels.to_numpy() == c].mean(0) - base for c in classes}
    lim = max(np.abs(d).max() for d in diffs.values())
    for i, cls in enumerate(classes):
        mean = robust[labels.to_numpy() == cls].mean(0)
        axes[0, i].imshow(mean, cmap="gray", interpolation="nearest")
        axes[1, i].imshow(diffs[cls], cmap=DIVERGING, vmin=-lim, vmax=lim, interpolation="nearest")
        axes[0, i].set_title(cls.replace("-", "-\n"), fontsize=7)
        for ax in axes[:, i]:
            ax.set_xticks([]), ax.set_yticks([])
    axes[0, 0].set_ylabel("mean", fontsize=8)
    axes[1, 0].set_ylabel("minus\nnormal", fontsize=8)
    fig.suptitle("Per-label mean of per-image normalised crops; bottom row: difference from No-Anomaly "
                 "(orange warmer, blue cooler)", x=0.02, ha="left", color=INK, fontsize=9)
    return save(fig, out, "mean_images.png")


def brightness(feats, out):
    fig, axes = plt.subplots(1, 2, figsize=(7.5, 2.8))
    bins = np.linspace(0, 1, 41)
    for ax, column, title in [(axes[0], "p50", "Panel median grey level (absolute)"),
                              (axes[1], "contrast_p99", "p99 minus median (relative contrast)")]:
        upper = np.percentile(feats[column], 99.5)
        b = bins if column == "p50" else np.linspace(0, upper, 41)
        for flag, color, name in [(0, NORMAL, "normal"), (1, ANOMALY, "anomaly")]:
            ax.hist(feats.loc[feats.is_anomaly == flag, column], bins=b, histtype="step",
                    linewidth=2, color=color, density=True, label=name)
        ax.set_title(title, loc="left")
        ax.set_yticks([])
        ax.set_ylabel("density")
    axes[0].legend(frameon=False)
    fig.suptitle("Training images: absolute brightness vs relative contrast", x=0.02, y=1.05, ha="left", color=INK)
    return save(fig, out, "brightness_vs_contrast.png")


def hotspot_location(images, labels, out):
    robust = normalize(images, "robust")
    classes = [c for c in sorted(labels.unique()) if c != "No-Anomaly"] + ["No-Anomaly"]
    fig, axes = plt.subplots(1, len(classes), figsize=(len(classes) * 0.75, 2.3))
    stats = []
    for ax, cls in zip(axes, classes):
        sel = robust[labels.to_numpy() == cls]
        flat = sel.reshape(len(sel), -1).argmax(1)
        rows, cols = np.unravel_index(flat, sel.shape[1:])
        heat = np.zeros(sel.shape[1:])
        np.add.at(heat, (rows, cols), 1)
        ax.imshow(heat / heat.sum(), cmap=LinearSegmentedColormap.from_list("seq", ["#ffffff", "#0e3d7e"]),
                  interpolation="nearest")
        ax.set_title(cls.replace("-", "-\n"), fontsize=7)
        ax.set_xticks([]), ax.set_yticks([])
        stats.append({"label": cls, "left_share": float((cols < sel.shape[2] / 2).mean()),
                      "top_share": float((rows < sel.shape[1] / 2).mean())})
    fig.suptitle("Where the hottest pixel falls, per label (darker = more images)", x=0.02, ha="left", color=INK, fontsize=9)
    return save(fig, out, "hotspot_location.png"), pd.DataFrame(stats)


def feature_auc(feats, out):
    rows = []
    y = feats.is_anomaly.to_numpy()
    for name in FEATURE_NAMES:
        auc = roc_auc_score(y, feats[name])
        rows.append({"feature": name, "auc": auc, "separation": abs(auc - 0.5) * 2,
                     "direction": "higher = anomaly" if auc >= 0.5 else "lower = anomaly",
                     "kind": "absolute" if name in ABSOLUTE else "relative"})
    table = pd.DataFrame(rows).sort_values("separation", ascending=False)
    top = table.head(20).iloc[::-1]
    fig, ax = plt.subplots(figsize=(6, 4.6))
    colors = [INK2 if k == "absolute" else NORMAL for k in top.kind]
    ax.hlines(top.feature, 0, top.separation, color=GRID, linewidth=2)
    ax.scatter(top.separation, top.feature, color=colors, s=36, zorder=3)
    ax.set_xlabel("|2 x AUC - 1| on training images (0 = useless, 1 = perfect)")
    ax.set_title("Single-feature separation of anomaly vs normal (top 20; grey = absolute brightness)", loc="left", fontsize=9)
    ax.set_xlim(0, 1)
    return save(fig, out, "feature_separation.png"), table


def per_class_auc(feats, top_features):
    normal = feats[feats.is_anomaly == 0]
    rows = {}
    for cls in sorted(feats.original_label.unique()):
        if cls == "No-Anomaly":
            continue
        sub = pd.concat([normal, feats[feats.original_label == cls]])
        rows[cls] = {f: roc_auc_score(sub.is_anomaly, sub[f]) for f in top_features}
    return pd.DataFrame(rows).T


def correlation(feats, out):
    corr = feats[FEATURE_NAMES].corr(method="spearman")
    fig, ax = plt.subplots(figsize=(7.5, 7))
    im = ax.imshow(corr, cmap=DIVERGING, vmin=-1, vmax=1)
    ax.set_xticks(range(len(FEATURE_NAMES)), FEATURE_NAMES, rotation=90, fontsize=6)
    ax.set_yticks(range(len(FEATURE_NAMES)), FEATURE_NAMES, fontsize=6)
    fig.colorbar(im, ax=ax, shrink=0.6, label="Spearman correlation")
    ax.set_title("Feature correlation on training images", loc="left")
    pairs = (corr.where(np.triu(np.ones(corr.shape, bool), 1)).stack().abs().sort_values(ascending=False))
    return save(fig, out, "feature_correlation.png"), pairs[pairs > 0.95]


def cv_feature_sets(feats, seed=42):
    """Out-of-fold logistic-regression scores inside the training split, per feature set."""
    y = feats.is_anomaly.to_numpy()
    sets = {"all": FEATURE_NAMES, "all except absolute": [f for f in FEATURE_NAMES if f not in ABSOLUTE]}
    sets.update({f"only {g}": cols for g, cols in FEATURE_GROUPS.items()})
    sets.update({f"all minus {g}": [f for f in FEATURE_NAMES if f not in cols] for g, cols in FEATURE_GROUPS.items()})
    folds = StratifiedGroupKFold(5, shuffle=True, random_state=seed)  # reviewed groups stay in one fold
    labels = feats.original_label.to_numpy()
    normal = labels == "No-Anomaly"
    rows, per_class = [], {}
    for name, cols in sets.items():
        model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000))
        score = cross_val_predict(model, feats[cols], y, cv=folds, groups=feats.group_id, method="predict_proba")[:, 1]
        top = np.argsort(-score, kind="stable")[: int(0.02 * len(score))]
        rows.append({"feature set": name, "n": len(cols), "AP": average_precision_score(y, score),
                     "ROC-AUC": roc_auc_score(y, score), "precision@top2%": y[top].mean()})
        if name in ("all", "all except absolute"):
            per_class[name] = {c: roc_auc_score(np.r_[np.zeros(normal.sum()), np.ones((labels == c).sum())],
                                                np.r_[score[normal], score[labels == c]])
                               for c in sorted(set(labels)) if c != "No-Anomaly"}
    return pd.DataFrame(rows), pd.DataFrame(per_class)


def md(df, floatfmt=".3f"):
    return df.to_markdown(floatfmt=floatfmt) if hasattr(df, "to_markdown") else df.to_string()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=ROOT / "data/processed/images.npz")
    parser.add_argument("--features", type=Path, default=ROOT / "data/processed/features.csv")
    parser.add_argument("--out", type=Path, default=ROOT / "reports/eda")
    parser.add_argument("--splits", type=Path, default=ROOT / "data/processed/splits.csv",
                        help="Source of group_id for grouped cross-validation.")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    data = np.load(args.cache, allow_pickle=True)
    train = data["split"] == "train"
    images, labels = data["images"][train], pd.Series(data["label"][train])
    feats = pd.read_csv(args.features, dtype={"image_id": str})
    feats = feats[feats.split == "train"].reset_index(drop=True)
    assert (feats.image_id.to_numpy() == data["image_id"][train]).all(), "features.csv and cache are out of order"
    groups = pd.read_csv(args.splits, dtype={"image_id": str}).set_index("image_id").group_id
    feats["group_id"] = groups.reindex(feats.image_id).to_numpy()
    if feats.group_id.isna().any():
        raise SystemExit(f"{args.splits} has no group_id for some training images; is it the split behind the cache?")

    figs = [class_counts(labels, args.out), example_grid(images, labels, args.out), mean_images(images, labels, args.out),
            brightness(feats, args.out)]
    fig, location = hotspot_location(images, labels, args.out)
    figs.append(fig)
    fig, auc = feature_auc(feats, args.out)
    figs.append(fig)
    fig, redundant = correlation(feats, args.out)
    figs.append(fig)
    per_class = per_class_auc(feats, auc.feature.head(8).tolist())
    cv, cv_class = cv_feature_sets(feats)

    px = images.reshape(len(images), -1)
    per_image = pd.DataFrame({"label": labels, "median": np.median(px, 1), "std": px.std(1),
                              "min": px.min(1), "max": px.max(1)})
    flat = per_image.assign(flat=per_image["std"] < 0.02).groupby("label").flat.agg(["sum", "mean"])
    flat.columns = ["n with std < 0.02", "share"]
    stats = per_image.groupby("label")[["median", "std", "min", "max"]].median()

    report = [
        "# EDA - training split only", "",
        f"Training images: {len(images):,} ({int(feats.is_anomaly.sum()):,} anomalous, "
        f"{int((feats.is_anomaly == 0).sum()):,} normal). Shape {images.shape[1]}x{images.shape[2]} (H x W), raw grey 0-1.",
        "Validation and test images were not loaded for this analysis.", "",
        "## Figures", "", *[f"![{f}]({f})" for f in figs], "",
        "## Per-image grey-level summary by label (medians over images)", "", md(stats), "",
        "## Near-flat crops (pixel std < 0.02)", "", md(flat, ".3f"), "",
        "## Hottest-pixel location balance (0.5 = symmetric)", "", md(location.set_index("label")), "",
        "## Single-feature separation, anomaly vs normal", "", md(auc.set_index("feature")), "",
        "## Per-label ROC-AUC vs No-Anomaly for the 8 most separating features", "", md(per_class), "",
        "## Highly redundant feature pairs (|Spearman| > 0.95)", "",
        md(redundant.rename("abs_spearman").to_frame()) if len(redundant) else "None.", "",
        "## 5-fold grouped CV inside the training split (StratifiedGroupKFold on group_id): logistic regression by feature set", "",
        "Out-of-fold scores; precision@top2% is the anomaly share among the highest-scored 2% of crops.", "",
        md(cv.set_index("feature set")), "",
        "## Out-of-fold ROC-AUC per anomaly label vs No-Anomaly", "", md(cv_class), "",
    ]
    (args.out / "eda_report.md").write_text("\n".join(report), encoding="utf-8")
    print(f"Wrote {len(figs)} figures and {args.out / 'eda_report.md'}")
    print(cv.to_string(index=False))
    print(cv_class.round(3).to_string())
    print(auc.head(12).to_string(index=False))
    print(per_class.round(3).to_string())
    print(location.round(3).to_string(index=False))
    print(flat.to_string())
    print(stats.round(3).to_string())
    print("redundant pairs:", len(redundant))
    print(redundant.head(15).to_string())


if __name__ == "__main__":
    main()
