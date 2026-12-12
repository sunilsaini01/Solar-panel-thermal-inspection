"""Verify src.predict against saved bundles: validation-score agreement and mixed-folder behaviour.

For each bundle:
  1. Score every validation image listed in --splits through src.predict.score_sources (the code path
     the CLI uses) and match scores by image ID against the bundle's validation_scores.csv.
  2. Run the CLI on a mixed folder (valid, corrupt and wrong-sized files) and check one row per file,
     descending scores with image-ID tie breaking, blank review flags while the threshold is unset,
     and error rows for every invalid file.
Writes a markdown summary; exits non-zero if any check fails.
"""

import argparse
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import predict  # noqa: E402


def saved_column(bundle_dir: Path) -> str:
    meta = json.loads((bundle_dir / "bundle.json").read_text(encoding="utf-8"))
    return "cnn" if meta["model_type"] == "cnn" else meta["candidate"]


def check_validation(bundle_dir, splits, tol):
    bundle = predict.load_bundle(bundle_dir)
    val = splits[splits.split == "validation"]
    table = predict.score_sources(((f"{r.image_id}.jpg", ROOT / r.path) for r in val.itertuples()), bundle)
    saved = pd.read_csv(bundle_dir / "validation_scores.csv", dtype={"image_id": str}).set_index("image_id")
    column = saved_column(bundle_dir)
    ok = table[table.status == "ok"].set_index("image_id")
    common = ok.index.intersection(saved.index)
    diff = np.abs(ok.loc[common, "anomaly_score"].astype(float) - saved.loc[common, column])
    return bundle, {"validation_rows": len(val), "scored": len(ok), "matched": len(common),
                    "missing_from_saved": int(len(ok) - len(common)), "max_abs_diff": float(diff.max()),
                    "pass": bool(len(common) == len(val) == len(saved) and diff.max() <= tol)}


def check_folder(bundle_dir, folder, bundle):
    files = predict.list_inputs(folder)
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "queue.csv"
        predict.main(["--bundle", str(bundle_dir), "--input", str(folder), "--out", str(out)])
        queue = pd.read_csv(out, dtype={"image_id": str}, keep_default_na=False)
    ok = queue[queue.status == "ok"]
    scores = ok.anomaly_score.astype(float).to_numpy()
    keys = list(zip(-scores, [predict._id_key(i) for i in ok.image_id], ok.file_name))
    errors = queue[queue.status != "ok"]
    result = {
        "files": len(files), "rows": len(queue), "ok": len(ok), "errors": len(errors),
        "one_row_per_file": sorted(queue.file_name) == sorted(p.name for p in files),
        "ranked_stably": keys == sorted(keys) and list(queue.index[: len(ok)]) == list(ok.index),
        "flags_blank": bool(bundle.threshold is None and (queue.review_flag == "").all()),
        "error_statuses": sorted(set(s.split(":")[0] for s in errors.status)),
        "versions": sorted(set(queue.model_version)),
    }
    result["pass"] = bool(result["one_row_per_file"] and result["ranked_stably"] and result["flags_blank"]
                          and set(result["error_statuses"]) == {"decode_error", "wrong_size"})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--bundles", nargs="+", type=Path, required=True)
    parser.add_argument("--splits", type=Path, default=ROOT / "data/processed/splits.csv")
    parser.add_argument("--folder", type=Path, default=ROOT / "data/demo_crops")
    parser.add_argument("--tol", type=float, default=1e-5)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    args.bundles = [b.resolve() for b in args.bundles]
    args.splits, args.folder, args.report = args.splits.resolve(), args.folder.resolve(), args.report.resolve()

    splits = pd.read_csv(args.splits, dtype={"image_id": str})
    lines = ["# Scorer verification", "", f"Splits: `{args.splits.relative_to(ROOT).as_posix()}` · tolerance {args.tol:g} · "
             f"mixed folder `{args.folder.relative_to(ROOT).as_posix()}`", "",
             "| bundle | model_version | val rows | matched | max abs diff | val pass | folder rows/files | ok | errors | ranked | flags blank | folder pass |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    versions, failed = {}, False
    for bundle_dir in args.bundles:
        bundle, v = check_validation(bundle_dir, splits, args.tol)
        f = check_folder(bundle_dir, args.folder, bundle)
        versions[bundle_dir.name] = bundle.model_version
        failed |= not (v["pass"] and f["pass"])
        lines.append(f"| {bundle_dir.relative_to(ROOT).as_posix()} | `{bundle.model_version}` | {v['validation_rows']} | "
                     f"{v['matched']} | {v['max_abs_diff']:.2e} | {v['pass']} | {f['rows']}/{f['files']} | {f['ok']} | "
                     f"{f['errors']} | {f['ranked_stably']} | {f['flags_blank']} | {f['pass']} |")
        print(bundle_dir.name, bundle.model_version, v, f)
    distinct = len(set(versions.values())) == len(versions)
    lines += ["", f"Distinct model versions across bundles: {distinct}", ""]
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {args.report}")
    if failed or not distinct:
        raise SystemExit("Verification FAILED")


if __name__ == "__main__":
    main()
