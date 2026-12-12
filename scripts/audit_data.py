"""Build an image manifest and an exclusion log for the Raptor Maps archive."""

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
LABELS = {
    "Cell", "Cell-Multi", "Cracking", "Diode", "Diode-Multi", "Hot-Spot",
    "Hot-Spot-Multi", "No-Anomaly", "Offline-Module", "Shadowing", "Soiling",
    "Vegetation",
}
FIELDS = ("image_id", "path", "original_label", "is_anomaly", "width", "height", "mode", "pixel_sha256")


def inspect_record(image_id, record, base):
    label = record["anomaly_class"]
    if label not in LABELS:
        raise ValueError(f"Unknown anomaly class {label!r}")
    path = (base / record["image_filepath"]).resolve()
    if not path.is_relative_to(base):
        raise ValueError("Image path is outside the dataset directory")
    with Image.open(path) as image:
        gray = image.convert("L")
        width, height = gray.size
        mode = image.mode
        digest = hashlib.sha256(f"{width}x{height}|".encode() + gray.tobytes()).hexdigest()
    return {
        "image_id": image_id,
        "path": (path.relative_to(ROOT) if path.is_relative_to(ROOT) else path).as_posix(),
        "original_label": label,
        "is_anomaly": int(label != "No-Anomaly"),
        "width": width,
        "height": height,
        "mode": mode,
        "pixel_sha256": digest,
    }


def write_csv(path, fields, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def audit(raw, out):
    candidates = [p for p in raw.rglob("module_metadata.json") if "__MACOSX" not in p.parts]
    if len(candidates) != 1:
        raise SystemExit(f"Expected one module_metadata.json under {raw}, found {len(candidates)}. Check extraction.")
    metadata = candidates[0]
    records = json.loads(metadata.read_text(encoding="utf-8-sig"))
    if not isinstance(records, dict):
        raise SystemExit("Expected a JSON object keyed by image ID.")

    decoded, errors = [], []
    labels_by_hash = defaultdict(set)
    base = metadata.parent.resolve()
    for image_id, record in records.items():
        try:
            row = inspect_record(image_id, record, base)
        except (OSError, KeyError, TypeError, ValueError, Image.DecompressionBombError) as error:
            errors.append({"image_id": image_id, "error": str(error)})
            continue
        decoded.append(row)
        labels_by_hash[row["pixel_sha256"]].add(row["original_label"])

    retained = []
    for row in decoded:
        labels = labels_by_hash[row["pixel_sha256"]]
        if len(labels) > 1:
            errors.append({"image_id": row["image_id"], "error": f"Identical pixels with conflicting labels: {sorted(labels)}"})
        else:
            retained.append(row)

    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "audit_errors.csv", ("image_id", "error"), errors)
    write_csv(out / "manifest.csv", FIELDS, retained)
    print(f"Records: {len(records)} | Decoded with known labels: {len(decoded)} | Retained: {len(retained)} | Excluded: {len(errors)}")
    if not retained:
        raise SystemExit(f"No usable images. See {out / 'audit_errors.csv'}")
    counts = Counter(row["original_label"] for row in retained)
    for label in sorted(LABELS):
        print(f"{label}: {counts[label]}")
    geometry = Counter((r["width"], r["height"], r["mode"]) for r in retained)
    for (width, height, mode), count in sorted(geometry.items()):
        print(f"{width} x {height} ({mode}): {count}")
    unique_hashes = {row["pixel_sha256"] for row in retained}
    print(f"Same-label exact duplicates beyond the first copy: {len(retained) - len(unique_hashes)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=ROOT / "data/raw/raptormaps")
    parser.add_argument("--out", type=Path, default=ROOT / "data/processed")
    args = parser.parse_args()
    audit(args.raw, args.out)
