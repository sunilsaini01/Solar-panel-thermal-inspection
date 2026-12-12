"""Render one original crop per observed class for visual inspection."""

import argparse
import csv
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps


ROOT = Path(__file__).resolve().parents[1]


def make_preview(manifest, out):
    if not manifest.is_file():
        raise SystemExit(f"Missing {manifest}. Run scripts/audit_data.py first.")
    examples = {}
    with manifest.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            examples.setdefault(row["original_label"], row)
    if not examples:
        raise SystemExit("The manifest has no retained images.")

    columns = min(4, len(examples))
    rows = (len(examples) + columns - 1) // columns
    cell_width, cell_height = 200, 220
    sheet = Image.new("RGB", (columns * cell_width, rows * cell_height), "white")
    draw = ImageDraw.Draw(sheet)
    for index, (label, row) in enumerate(sorted(examples.items())):
        x = (index % columns) * cell_width
        y = (index // columns) * cell_height
        with Image.open(ROOT / row["path"]) as image:
            crop = ImageOps.contain(image.convert("L"), (180, 170), Image.Resampling.NEAREST)
            sheet.paste(crop, (x + (cell_width - crop.width) // 2, y + (180 - crop.height) // 2))
        draw.text((x + 10, y + 181), label, fill="black")
        draw.text((x + 10, y + 198), f"ID {row['image_id']}", fill="black")
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out)
    print(f"Saved {len(examples)} class examples to {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=ROOT / "data/processed/manifest.csv")
    parser.add_argument("--out", type=Path, default=ROOT / "reports/class_examples.png")
    args = parser.parse_args()
    make_preview(args.manifest, args.out)
