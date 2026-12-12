r"""Local Streamlit reviewer for the frozen baseline release.

    .\.venv\Scripts\python.exe -m streamlit run app.py

Upload thermal module crops (or load the validation demo folder), review the queue ranked by inspection
priority, open each original crop enlarged, and download the same CSV the CLI writes. Scoring goes through
src.predict.load_bundle and score_sources (via src.reviewer), so preprocessing, ranking, per-file errors and
the review threshold are the CLI's.
"""

from pathlib import Path

import streamlit as st

from src import reviewer

st.set_page_config(page_title="Thermal module review queue", layout="wide")


@st.cache_resource
def get_release():
    return reviewer.load_release_bundle()


@st.cache_data(show_spinner="Scoring crops…", max_entries=8)
def get_scores(files: tuple, _bundle, model_version: str):
    return reviewer.score_files(list(files), _bundle)


try:
    bundle, info = get_release()
except (FileNotFoundError, ValueError) as error:
    st.title("Thermal module review queue")
    st.error("No frozen model release could be loaded, so crops can't be scored.")
    st.markdown(
        "The app scores with the release named in `artifacts/release/LATEST.json`. Make sure that file and the "
        "release folder it points to (for example `artifacts/release/r1-baseline_v3/`) are present. To build a "
        "release locally, run the pipeline in the README up to `python -m src.evaluate`.")
    st.caption(f"Details: {type(error).__name__}")
    st.stop()
threshold = info["threshold"]

st.title("Thermal module review queue")
st.caption(f"Model version `{info['model_version']}` · review threshold `{info['threshold_repr']}`")

with st.sidebar:
    st.header("Model")
    st.markdown(f"**Release** `{info['release_id']}`  \n**Version** `{info['model_version']}`  \n"
                f"**Weights SHA-256** `{info['weights_sha256'][:12]}…`  \n**Frozen** {info['created_utc']}")
    st.markdown(f"Review threshold **{info['threshold_repr']}**, fixed on validation data, where it caught "
                f"{info['validation_recall']:.0%} of faults with {info['validation_false_alerts_per_100_normal']:.0f} "
                "false alerts per 100 normal crops.")
    st.header("Input")
    source = st.radio("Crops to review", ["Upload crops", "Demo folder (validation crops)"])
    demo_folder = st.text_input("Demo folder", str(reviewer.DEMO_FOLDER.relative_to(reviewer.ROOT)),
                                disabled=source == "Upload crops")
    scale = st.slider("Enlargement (nearest-neighbour)", 4, 16, 10)

files = []
if source == "Upload crops":
    uploads = st.file_uploader("Thermal module crops: grayscale, 24 px wide × 40 px high. Landscape crops (40 px wide × 24 px high) are "
                               "accepted and rotated for scoring; other sizes and unreadable files are listed as errors.",
                               accept_multiple_files=True)
    files = [(u.name, u.getvalue()) for u in uploads or []]
else:
    folder = reviewer.ROOT / demo_folder
    if folder.is_dir():
        files = reviewer.read_folder(folder)
        st.info(f"Demo: {len(files)} files from `{demo_folder}` (validation crops plus deliberately invalid files).")
    else:
        st.warning(f"`{demo_folder}` not found. The demo crops come from the dataset, so they are not in the "
                   "repository; upload crops instead, or build the folder locally with "
                   "`.\\.venv\\Scripts\\python.exe scripts\\make_demo_folder.py`.")

files, dropped = reviewer.dedupe(files)
if dropped:
    st.warning("Files with a repeated name were skipped (only the first is scored): " + ", ".join(dropped))
if not files:
    st.write("Upload one or more crops to build the queue.")
    st.stop()

table = get_scores(tuple(files), bundle, info["model_version"])
queue, errors, c = reviewer.queue_view(table), reviewer.error_view(table), reviewer.counts(table)

cols = st.columns(5)
cols[0].metric("Files", c["files"])
cols[1].metric("Scored", c["scored"])
cols[2].metric("Errors", c["errors"])
cols[3].metric("Above review threshold", c["above_threshold"])
cols[4].metric("Top 20 shortlist", c["top_k"])

with st.expander("How to read the queue", expanded=True):
    st.markdown(
        f"""
* **Inspection priority** is the model's anomaly score (0 to 1). Higher means *look at this crop sooner*.
  The queue is sorted by its full-precision value; ties go to the lower image ID. It is a ranking signal, not
  a calibrated chance that the module is faulty, and it does not name the fault type.
* **Top 20** is a fixed-size shortlist: the first 20 rows of *this batch*, whatever their scores. It always has
  20 crops (or every crop, if fewer were scored), even in a batch with no faults.
* **Above the review threshold** (flag `true`) means priority ≥ {info['threshold_repr']}, a cut-off fixed in
  advance. How many crops pass depends on the batch, from none to all of them.
* In this batch, {c['top_k_above_threshold']} of the top {c['top_k']} are above the threshold and
  {c['above_threshold_outside_top_k']} crops above the threshold fall outside the top 20, so review those as well.
"""
    )

st.subheader("Queue")
display = queue.assign(
    review_flag=queue.review_flag.map({"true": "⚑ above threshold", "false": "below threshold"}),
    in_top_20=queue.in_top_20.map({True: "top 20", False: ""}),
)
st.dataframe(
    display, hide_index=True, width="stretch",
    column_config={
        "rank": st.column_config.NumberColumn("Rank", width="small"),
        "file_name": "File",
        "inspection_priority": st.column_config.TextColumn("Inspection priority (full precision)"),
        "review_flag": "Review flag",
        "in_top_20": "Shortlist",
        "image_id": "Image ID",
    },
)

st.download_button("Download CSV (same format as python -m src.predict)", reviewer.export_csv(table),
                   file_name=f"review_queue_{info['release_id']}.csv", mime="text/csv")

if not errors.empty:
    st.subheader(f"Files that could not be scored ({len(errors)})")
    st.dataframe(errors.rename(columns={"file_name": "File", "status": "Error"}), hide_index=True, width="stretch")

if not queue.empty:
    st.subheader("Open a crop")
    labels = [f"#{r.rank} · {r.file_name} · priority {float(r.inspection_priority):.4f}" for r in queue.itertuples()]
    choice = st.selectbox("Crop (in queue order)", range(len(queue)), format_func=labels.__getitem__)
    row = queue.iloc[choice]
    data = dict(files)[row.file_name]
    image, (w, h) = reviewer.enlarged(data, scale)
    left, right = st.columns([1, 2])
    # PNG, not Streamlit's default JPEG re-encoding, so the browser gets the exact nearest-neighbour pixels;
    # a fixed pixel width stops the browser from stretching it to the column with smoothing.
    left.image(image, output_format="PNG", width=image.width,
               caption=f"{row.file_name}, original {w} px wide × {h} px high shown at {scale}×, nearest-neighbour")
    flagged = row.review_flag == "true"
    right.markdown(
        f"**Rank** {row['rank']} of {len(queue)}{' · in the top 20' if row.in_top_20 else ' · outside the top 20'}  \n"
        f"**Inspection priority** `{row.inspection_priority}`  \n"
        f"**Review flag** {'⚑ `true`: above' if flagged else '`false`: below'} the review threshold "
        f"`{info['threshold_repr']}`  \n**Image ID** {row.image_id}"
    )
    if w > h:
        right.caption("Landscape crop: shown as uploaded; it was rotated to portrait for scoring, as in the CLI.")
