"""Build a mixed demo folder of validation crops plus invalid files for checking the batch scorer.

Contents (data/demo_crops by default; the folder is git-ignored because it holds dataset images):
  * N random validation crops (original JPEG bytes, named <image_id>.jpg)
  * <id>_copy.png      lossless copy of one crop -> exact score tie with <id>.jpg
  * rot_<id>.png       one crop rotated to 40 x 24 landscape -> accepted and rotated back
  * corrupt.jpg        random bytes                      -> decode_error
  * truncated.jpg      first half of a real JPEG         -> decode_error
  * empty.jpg          zero bytes                        -> decode_error
  * notes.txt          plain text                        -> decode_error
  * wrong_size.png     64 x 64 grayscale                 -> wrong_size
Validation crops only: never use test crops for demos.

Safety: the script never deletes a directory tree. An existing --out folder is reused only if every entry
in it is a regular file that this run is about to write or that an earlier run recorded in the folder's
.demo_manifest.json; those files are replaced. Anything else (a subfolder, an unrelated file, --out being a
file) stops the script before it changes anything.
"""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ".demo_manifest.json"
FIXED_FILES = ("corrupt.jpg", "truncated.jpg", "empty.jpg", "notes.txt", "wrong_size.png")


def planned_names(val: pd.DataFrame) -> list[str]:
    first, second = val.iloc[0], val.iloc[1]
    return ([f"{i}.jpg" for i in val.image_id] + [f"{first.image_id}_copy.png", f"rot_{second.image_id}.png"]
            + list(FIXED_FILES))


def prepare_out(out: Path, names: list[str]) -> None:
    """Create --out, or clear only files this script owns. Refuses (SystemExit) before changing anything."""
    if out.exists() and not out.is_dir():
        raise SystemExit(f"--out {out} exists and is not a folder; nothing changed.")
    if not out.exists():
        out.mkdir(parents=True)
        return
    owned = set(names) | {MANIFEST}
    manifest = out / MANIFEST
    if manifest.is_file():
        try:
            owned |= set(json.loads(manifest.read_text(encoding="utf-8"))["files"])
        except (ValueError, KeyError, TypeError):
            raise SystemExit(f"{manifest} is unreadable; nothing changed.")
    entries = list(out.iterdir())
    foreign = sorted(e.name + ("/" if e.is_dir() else "") for e in entries
                     if e.is_symlink() or not e.is_file() or e.name not in owned)
    if foreign:
        shown = ", ".join(foreign[:5]) + (f" and {len(foreign) - 5} more" if len(foreign) > 5 else "")
        raise SystemExit(f"--out {out} is not empty and holds entries this script did not create ({shown}). "
                         "Nothing was deleted; choose an empty or new folder.")
    for entry in entries:
        entry.unlink()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--splits", type=Path, default=ROOT / "data/processed/split_v3/splits.csv")
    parser.add_argument("--out", type=Path, default=ROOT / "data/demo_crops_v3")
    parser.add_argument("--n", type=int, default=40)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args(argv)

    splits = pd.read_csv(args.splits, dtype={"image_id": str})
    val = splits[splits.split == "validation"].sample(args.n, random_state=args.seed)
    names = planned_names(val)
    prepare_out(args.out, names)
    for row in val.itertuples():
        shutil.copyfile(ROOT / row.path, args.out / f"{row.image_id}.jpg")

    first, second = val.iloc[0], val.iloc[1]
    with Image.open(ROOT / first.path) as image:
        image.convert("L").save(args.out / f"{first.image_id}_copy.png")
    with Image.open(ROOT / second.path) as image:
        image.convert("L").transpose(Image.Transpose.ROTATE_270).save(args.out / f"rot_{second.image_id}.png")

    rng = np.random.default_rng(args.seed)
    (args.out / "corrupt.jpg").write_bytes(rng.integers(0, 256, 2048, dtype=np.uint8).tobytes())
    raw = (ROOT / first.path).read_bytes()
    (args.out / "truncated.jpg").write_bytes(raw[: len(raw) // 2])
    (args.out / "empty.jpg").write_bytes(b"")
    (args.out / "notes.txt").write_text("not an image\n", encoding="utf-8")
    Image.fromarray(np.full((64, 64), 128, np.uint8)).save(args.out / "wrong_size.png")

    (args.out / MANIFEST).write_text(json.dumps({"splits": str(args.splits.name), "n": args.n, "seed": args.seed,
                                                 "files": names}, indent=2), encoding="utf-8")
    assert sorted(p.name for p in args.out.iterdir() if p.name != MANIFEST) == sorted(names)
    print(f"Wrote {len(names)} files to {args.out} "
          f"({args.n} validation crops, 2 derived crops, 5 invalid files)")


if __name__ == "__main__":
    main()
