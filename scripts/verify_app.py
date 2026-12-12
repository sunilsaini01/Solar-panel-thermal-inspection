"""Check that the Streamlit reviewer and the CLI give the same result for the same mixed folder.

    python scripts/verify_app.py --folder data/demo_crops_v3 --report reports/v3/app_verification.md

1. CLI: python -m src.predict --bundle <release> --input <folder> --out <tmp>.csv (file paths).
2. App logic: the folder's files as (name, bytes) pairs, the way uploads arrive, through
   src.reviewer.score_files; its download bytes (src.reviewer.export_csv) must equal the CLI file byte for byte.
3. Rendered app: app.py run headless with streamlit.testing.v1.AppTest on the demo-folder source; the queue
   table (file, rank, full-precision score, flag), the error table and the model version shown must match the CLI.
Exit code 1 if any check fails.
"""

import argparse
import sys
import tempfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import predict, reviewer  # noqa: E402


def cli_csv(release: Path, folder: Path, out: Path) -> bytes:
    predict.main(["--bundle", str(release), "--input", str(folder), "--out", str(out)])
    return out.read_bytes()


def rendered_app(folder: Path):
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=300).run()
    at.radio[0].set_value("Demo folder (validation crops)").run()
    at.text_input[0].set_value(folder.resolve().relative_to(ROOT).as_posix()).run()
    if at.exception:
        raise SystemExit(f"app raised: {at.exception}")
    queue, errors = at.dataframe[0].value, (at.dataframe[1].value if len(at.dataframe) > 1 else pd.DataFrame(columns=["File", "Error"]))
    shown = " ".join(c.value for c in at.caption)
    return queue, errors, shown


def compare(folder: Path, release: Path) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        cli_bytes = cli_csv(release, folder, Path(tmp) / "cli.csv")
    cli = pd.read_csv(pd.io.common.BytesIO(cli_bytes), dtype=str, keep_default_na=False)
    cli_ok, cli_err = cli[cli.status == "ok"].reset_index(drop=True), cli[cli.status != "ok"].reset_index(drop=True)

    bundle, info = reviewer.load_release_bundle(release)
    app_table = reviewer.score_files(reviewer.read_folder(folder), bundle)
    app_bytes = reviewer.export_csv(app_table)

    queue, errors, caption = rendered_app(folder)
    flag_text = queue.review_flag.map({"⚑ above threshold": "true", "below threshold": "false"})
    checks = {
        "download_bytes_equal_cli_csv": app_bytes == cli_bytes,
        "rendered_file_order": queue.file_name.tolist() == cli_ok.file_name.tolist(),
        "rendered_ranks": queue["rank"].astype(int).tolist() == list(range(1, len(cli_ok) + 1)),
        "rendered_scores_exact": queue.inspection_priority.tolist() == cli_ok.anomaly_score.tolist(),
        "rendered_flags": flag_text.tolist() == cli_ok.review_flag.tolist(),
        "rendered_top_20": queue.in_top_20.eq("top 20").tolist() == [i < 20 for i in range(len(cli_ok))],
        "rendered_errors": errors.File.tolist() == cli_err.file_name.tolist() and errors.Error.tolist() == cli_err.status.tolist(),
        "error_rows_blank_score_and_flag": bool((cli_err.anomaly_score == "").all() and (cli_err.review_flag == "").all()),
        "model_version_shown": info["model_version"] in caption and set(cli.model_version) == {info["model_version"]},
    }
    return {"folder": folder, "release": release, "info": info, "cli": cli, "checks": checks, "pass": all(checks.values())}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--folder", type=Path, default=reviewer.DEMO_FOLDER)
    parser.add_argument("--release", type=Path, default=None, help="Release directory (default: LATEST.json)")
    parser.add_argument("--report", type=Path, default=ROOT / "reports/v3/app_verification.md")
    args = parser.parse_args()
    release = (args.release or reviewer.release_dir_from_latest()).resolve()
    r = compare(args.folder.resolve(), release)
    cli = r["cli"]
    ok = cli[cli.status == "ok"]
    lines = [
        "# Reviewer app vs CLI", "",
        f"Folder `{args.folder.resolve().relative_to(ROOT).as_posix()}` (validation crops plus invalid files): {len(cli)} files, "
        f"{len(ok)} scored, {len(cli) - len(ok)} errors, {int((ok.review_flag == 'true').sum())} above the review threshold.",
        f"Release `{r['info']['model_version']}`, threshold `{r['info']['threshold_repr']}`.", "",
        "| Check | Result |", "|---|---|",
        *[f"| {name.replace('_', ' ')} | {'pass' if passed else '**FAIL**'} |" for name, passed in r["checks"].items()], "",
        "The app scores uploads as in-memory bytes; the CLI reads file paths. Both go through "
        "`src.predict.load_bundle` and `score_sources`, and the download uses the CLI's serializer (`csv_text`). "
        "The rendered table was read from `app.py` run headless with Streamlit's AppTest on the demo-folder input, "
        "which uses the same (name, bytes) path as uploads.", "",
    ]
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    if not r["pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
