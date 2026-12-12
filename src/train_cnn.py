"""Train the compact grayscale CNN (plan.md section 3C) on the frozen split.

    python -m src.train_cnn --splits data/processed/splits.csv --out artifacts/cnn            # train
    python -m src.train_cnn --dry-run                                                        # checks only

Data:  data/processed/images.npz (python -m src.preprocess), verified against splits.csv.
       Only train and validation rows are loaded into tensors; test rows are dropped on load and
       never reach training, checkpoint selection or this script's reports.
Input: (N, 1, 40, 24) float32 = (batch, channel, height, width) at native geometry.
       Per-image normalisation (--normalization, default raw), then standardised with the mean and
       std of TRAINING images only (cross-checked against data/processed/pixel_stats.json).
Label: 1 = anomaly (original_label != "No-Anomaly"), 0 = No-Anomaly. Score = sigmoid(logit).
Model: conv3x3(1->16)-ReLU-maxpool2 -> conv3x3(16->32)-ReLU-maxpool2 -> global avg pool -> linear(32->1).
Train: BCEWithLogitsLoss, Adam lr 1e-3, batch 64, up to 20 epochs. After each epoch the model scores
       the validation split; the checkpoint with the highest validation average precision on the primary
       cohort (one representative per reviewed group; see train_baseline.validation_cohorts) is kept.
       Optional single changes per experiment: --hflip (horizontal flips; vertical flips are not
       offered because Cell/Vegetation faults cluster at the bottom edge), --subset N (wiring check).

Outputs in --out: model.pt (best state_dict), bundle.json (architecture, preprocessing, normalisation
stats, positive label, split hash, history, validation metrics; threshold unset), history.csv,
validation_scores.csv. --dry-run verifies environment, loader, label mapping, tensor shapes and one
forward pass on a training batch, and writes nothing.
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from .preprocess import HEIGHT, NORMALIZATIONS, PREPROCESS_VERSION, WIDTH, PreprocessConfig, normalize
from .predict import file_sha256, versioned
from .train_baseline import cohort_metrics, sha256, validation_cohorts

ROOT = Path(__file__).resolve().parents[1]
POSITIVE_LABEL = 1
ARCHITECTURE = "conv16-conv32-gap-linear"


def build_model():
    import torch.nn as nn

    return nn.Sequential(
        nn.Conv2d(1, 16, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2),   # 40x24 -> 20x12
        nn.Conv2d(16, 32, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2),  # 20x12 -> 10x6
        nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(32, 1),                  # -> one logit
    )


def load_data(splits_csv: Path, cache: Path, normalization: str, stats_json: Path | None):
    """Return train/validation arrays and metadata. Test rows are discarded here."""
    splits = pd.read_csv(splits_csv, dtype={"image_id": str})
    if not cache.exists():
        raise SystemExit(f"Missing {cache}. Run: python -m src.preprocess")
    data = np.load(cache, allow_pickle=True)
    if list(data["image_id"]) != list(splits.image_id) or list(data["split"]) != list(splits.split):
        raise SystemExit(f"{cache} does not match {splits_csv}. Rerun: python -m src.preprocess")

    expected = (splits.original_label != "No-Anomaly").astype(int).to_numpy()
    if not (splits.is_anomaly.to_numpy() == expected).all() or not (data["is_anomaly"] == expected).all():
        raise SystemExit("Label mapping mismatch: is_anomaly must equal original_label != 'No-Anomaly'.")

    keep = splits.split.isin(["train", "validation"]).to_numpy()
    images = normalize(data["images"][keep], normalization)
    del data
    part = splits.split.to_numpy()[keep]
    train, val = part == "train", part == "validation"
    assert not (part == "test").any()

    mean, std = float(images[train].mean()), float(images[train].std())
    if stats_json and stats_json.exists():
        saved = json.loads(stats_json.read_text(encoding="utf-8")).get(normalization)
        if saved and (abs(saved["mean"] - mean) > 1e-4 or abs(saved["std"] - std) > 1e-4):
            raise SystemExit(f"{stats_json} is stale for this split (saved mean {saved['mean']:.5f}, "
                             f"computed {mean:.5f}). Rerun: python -m src.preprocess")
    x = ((images - mean) / std).astype(np.float32)[:, None, :, :]
    rows = splits[keep].reset_index(drop=True)
    return {
        "x_train": x[train], "y_train": expected[keep][train].astype(np.float32),
        "x_val": x[val], "y_val": expected[keep][val].astype(np.float32),
        "val_rows": rows[val].reset_index(drop=True), "train_labels": rows.original_label[train].to_numpy(),
        "mean": mean, "std": std, "n_test_dropped": int((~keep).sum()),
    }


def loaders(d, batch_size, seed, subset):
    import torch
    from torch.utils.data import DataLoader, TensorDataset

    x_train, y_train = d["x_train"], d["y_train"]
    if subset:
        pick = np.random.default_rng(seed).choice(len(x_train), subset, replace=False)
        x_train, y_train = x_train[pick], y_train[pick]
    generator = torch.Generator().manual_seed(seed)
    train = DataLoader(TensorDataset(torch.from_numpy(x_train), torch.from_numpy(y_train)),
                       batch_size=batch_size, shuffle=True, generator=generator)
    val = DataLoader(TensorDataset(torch.from_numpy(d["x_val"]), torch.from_numpy(d["y_val"])),
                     batch_size=512, shuffle=False)
    return train, val


def predict_scores(model, loader):
    import torch

    model.eval()
    out = []
    with torch.no_grad():
        for xb, _ in loader:
            out.append(torch.sigmoid(model(xb)).squeeze(1).numpy())
    return np.concatenate(out).astype(np.float64)


def dry_run(args, d):
    import torch
    import torch.nn as nn

    print("== Environment")
    print(f"python {platform.python_version()} | torch {torch.__version__} | threads {torch.get_num_threads()} "
          f"| CUDA {torch.cuda.is_available()} | device cpu")
    print("== Data")
    print(f"train {len(d['x_train'])} | validation {len(d['x_val'])} | test rows dropped on load {d['n_test_dropped']}")
    print(f"normalization {args.normalization} | training-only mean {d['mean']:.5f} std {d['std']:.5f}")
    print("== Label mapping (1 = anomaly)")
    table = pd.crosstab(d["train_labels"], d["y_train"].astype(int))
    print(table.to_string())
    assert table.loc["No-Anomaly"].get(1, 0) == 0 and table.drop(index="No-Anomaly").get(0, pd.Series([0])).sum() == 0

    train_loader, val_loader = loaders(d, args.batch_size, args.seed, args.subset)
    xb, yb = next(iter(train_loader))
    print("== Tensors")
    print(f"train batch x {tuple(xb.shape)} {xb.dtype} range [{xb.min():.3f}, {xb.max():.3f}] | y {tuple(yb.shape)} "
          f"{yb.dtype} positives {int(yb.sum())}/{len(yb)}")
    vx, vy = next(iter(val_loader))
    print(f"val batch   x {tuple(vx.shape)} | y {tuple(vy.shape)}; batches/epoch train {len(train_loader)} val {len(val_loader)}")
    assert tuple(xb.shape[1:]) == (1, HEIGHT, WIDTH)

    torch.manual_seed(args.seed)
    model = build_model()
    before = [p.detach().clone() for p in model.parameters()]
    model.eval()
    with torch.no_grad():
        logits = model(xb)
        loss = nn.BCEWithLogitsLoss()(logits.squeeze(1), yb)
    print("== Forward pass (no gradients, no optimizer)")
    print(f"parameters {sum(p.numel() for p in model.parameters())} | logits {tuple(logits.shape)} "
          f"| initial loss {loss.item():.4f} (ln 2 = 0.6931 for an uninformed model)")
    assert tuple(logits.shape) == (len(xb), 1) and torch.isfinite(logits).all()
    assert all(torch.equal(a, b) for a, b in zip(before, model.parameters()))
    print("Dry run passed. No optimizer step was taken and nothing was written.")


def train(args, d):
    import torch
    import torch.nn as nn

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if args.threads:
        torch.set_num_threads(args.threads)
    train_loader, val_loader = loaders(d, args.batch_size, args.seed, args.subset)
    model = build_model()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    loss_fn = nn.BCEWithLogitsLoss()
    y_val = d["y_val"].astype(int)
    val_rows = d["val_rows"]
    cohorts = validation_cohorts(val_rows)
    ids = pd.to_numeric(val_rows.image_id).to_numpy()
    labels = val_rows.original_label.to_numpy()

    args.out.mkdir(parents=True, exist_ok=True)
    history, best = [], {"ap": -1.0}
    for epoch in range(1, args.epochs + 1):
        start = time.perf_counter()
        model.train()
        total, seen = 0.0, 0
        for xb, yb in train_loader:
            if args.hflip:
                flip = torch.rand(len(xb)) < 0.5
                xb = torch.where(flip[:, None, None, None], xb.flip(-1), xb)
            optimizer.zero_grad()
            loss = loss_fn(model(xb).squeeze(1), yb)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(xb)
            seen += len(xb)
        score = predict_scores(model, val_loader)
        m = cohort_metrics(y_val, score, ids, labels, cohorts)
        row = {"epoch": epoch, "train_loss": total / seen, "val_ap": m["average_precision"],
               "val_roc_auc": m["roc_auc"], "seconds": round(time.perf_counter() - start, 1)}
        history.append(row)
        improved = m["average_precision"] > best["ap"]
        if improved:
            best = {"ap": m["average_precision"], "epoch": epoch, "metrics": m, "score": score}
            torch.save(model.state_dict(), args.out / "model.pt")
        print(f"epoch {epoch:2d} loss {row['train_loss']:.4f} val AP {row['val_ap']:.4f} AUC {row['val_roc_auc']:.4f} "
              f"({row['seconds']}s){'  * best' if improved else ''}")
        if args.patience and epoch - best["epoch"] >= args.patience:
            print(f"Stopping: no validation AP gain for {args.patience} epochs.")
            break

    pd.DataFrame(history).to_csv(args.out / "history.csv", index=False)
    scores = val_rows[["image_id", "original_label", "is_anomaly"]].assign(cnn=best["score"])
    for name, mask in cohorts.items():
        scores[f"in_{name}"] = mask
    weights_sha = file_sha256(args.out / "model.pt")
    scores.sort_values("cnn", ascending=False, kind="stable").to_csv(args.out / "validation_scores.csv",
                                                                     index=False, float_format="%.6f")
    bundle = {
        "model_type": "cnn", "architecture": ARCHITECTURE, "model_file": "model.pt",
        "model_version": versioned(f"cnn-{ARCHITECTURE}-{datetime.now(timezone.utc):%Y%m%d}-split{sha256(args.splits)[:8]}",
                                   weights_sha),
        "weights_sha256": weights_sha,
        "input_shape": [1, HEIGHT, WIDTH], "preprocess": PreprocessConfig(normalization=args.normalization).__dict__,
        "preprocess_version": PREPROCESS_VERSION,
        "standardize": {"mean": d["mean"], "std": d["std"], "fitted_on": "train split only"},
        "positive_label": POSITIVE_LABEL, "positive_meaning": "original_label != 'No-Anomaly'",
        "score": "sigmoid(logit), a ranking signal, not a calibrated probability", "threshold": None,
        "training": {"epochs_max": args.epochs, "best_epoch": best["epoch"], "batch_size": args.batch_size,
                     "lr": args.lr, "optimizer": "Adam", "loss": "BCEWithLogitsLoss", "hflip": args.hflip,
                     "subset": args.subset, "seed": args.seed, "patience": args.patience,
                     "selection": "max validation average precision (primary cohort)"},
        "data": {"splits_csv": str(args.splits.relative_to(ROOT)) if args.splits.is_relative_to(ROOT) else str(args.splits),
                 "splits_sha256": sha256(args.splits), "n_train": int(len(d["x_train"]) if not args.subset else args.subset),
                 "n_validation": int(len(d["x_val"])), "n_validation_primary": int(cohorts["primary"].sum()),
                 "test_used": False},
        "validation": best["metrics"], "history": history,
        "environment": {"python": platform.python_version(), "torch": torch.__version__,
                        "threads": torch.get_num_threads(), "platform": platform.platform()},
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    (args.out / "bundle.json").write_text(json.dumps(bundle, indent=2, default=str), encoding="utf-8")
    print(f"Best epoch {best['epoch']}: val AP {best['ap']:.4f}. Saved {args.out / 'model.pt'} and bundle.json")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--splits", type=Path, default=ROOT / "data/processed/splits.csv")
    parser.add_argument("--cache", type=Path, default=ROOT / "data/processed/images.npz")
    parser.add_argument("--stats", type=Path, default=ROOT / "data/processed/pixel_stats.json")
    parser.add_argument("--out", type=Path, default=ROOT / "artifacts/cnn")
    parser.add_argument("--normalization", choices=NORMALIZATIONS, default="raw")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--hflip", action="store_true", help="Random horizontal flips during training.")
    parser.add_argument("--subset", type=int, default=0, help="Train on N random training crops (wiring check).")
    parser.add_argument("--patience", type=int, default=0, help="Stop after N epochs without val AP gain (0 = off).")
    parser.add_argument("--threads", type=int, default=0, help="torch CPU threads (0 = torch default).")
    parser.add_argument("--dry-run", action="store_true", help="Verify data, shapes and one forward pass; no training.")
    args = parser.parse_args(argv)
    for name in ("splits", "cache", "stats", "out"):
        setattr(args, name, getattr(args, name).resolve())

    d = load_data(args.splits, args.cache, args.normalization, args.stats)
    if args.dry_run:
        dry_run(args, d)
    else:
        train(args, d)


if __name__ == "__main__":
    main()
