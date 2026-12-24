"""ForFire research dashboard.

    streamlit run app/main.py

Every number and image shown comes from a saved file under outputs/ or
data/processed/. Nothing is simulated: a panel that has no data yet says so.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
METRICS = ROOT / "outputs" / "metrics"
PREDICTIONS = ROOT / "outputs" / "predictions"
FIGURES = ROOT / "outputs" / "figures"
REPORT = ROOT / "outputs" / "report" / "summary.md"

st.set_page_config(page_title="ForFire AI", page_icon="🔥", layout="wide")
st.markdown(
    """
    <style>
    .stApp { background: #141a26; color: #e8ecf3; }
    section[data-testid="stSidebar"] { background: #1b2333; }
    h1, h2, h3, p, label, div[data-testid="stMetricValue"] { color: #e8ecf3; }
    .stMetric { background: #1b2333; border: 1px solid #2a3550; border-radius: 6px; padding: 8px; }
    .banner { background: #3a2410; border-left: 4px solid #e8732a; padding: 8px 12px; margin-bottom: 12px; }
    table td, table th { color: #e8ecf3 !important; }
    div[data-testid="stDataFrame"] { background: #1b2333; }
    </style>
    """,
    unsafe_allow_html=True,
)
st.markdown('<div class="banner">Research prototype. Every output is an <b>AI prediction that requires '
            'human verification</b>; nothing here is a confirmed emergency.</div>', unsafe_allow_html=True)


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def metric_sets() -> dict[str, dict]:
    return {p.name.removesuffix("_test.json"): load_json(p) for p in sorted(METRICS.glob("*_test.json"))}


def pct(value) -> str:
    return "not available" if value is None else f"{100 * value:.1f}%"


page = st.sidebar.radio("Page", ["Overview", "Evaluation", "Experiments", "Predictions", "Report and figures"])
st.sidebar.caption("ForFire AI - D-Fire + Qwen3-VL 2B")

if page == "Overview":
    st.title("ForFire AI")
    col1, col2, col3 = st.columns(3)
    summary = load_json(ROOT / "data" / "processed" / "vlm_data_summary.json")
    if summary:
        splits = summary.get("splits", {})
        col1.metric("Training records", f"{splits.get('train', {}).get('records', 0):,}")
        col2.metric("Validation records", f"{splits.get('val', {}).get('records', 0):,}")
        col3.metric("Test records", f"{splits.get('test', {}).get('records', 0):,}")
        st.write(f"Split source: `{summary.get('split_source')}`   |   class mapping: {summary.get('class_mapping')}"
                 f"   |   images excluded for broken annotations: {sum(summary.get('excluded', {}).values())}")
    else:
        st.info("No dataset summary found. Run scripts/prepare_vlm_data.py first.")
    st.subheader("Trained models")
    registry = load_json(ROOT / "outputs" / "experiments.json") or []
    if registry:
        st.dataframe(pd.DataFrame([{
            "run": r["run_id"], "model": r.get("model"), "LoRA rank": r.get("lora", {}).get("r"),
            "vision adapted": r.get("lora", {}).get("finetune_vision_layers"),
            "steps": r.get("result", {}).get("optimizer_steps"),
            "minutes": round((r.get("result", {}).get("seconds") or 0) / 60, 1),
            "last training loss": r.get("result", {}).get("loss", {}).get("last_logged_loss"),
            "peak VRAM GB": r.get("result", {}).get("gpu_memory", {}).get("peak_allocated_gb"),
            "adapter": r.get("adapter_path"),
        } for r in registry]), width="stretch", hide_index=True)
    else:
        st.info("No training run recorded yet.")
    st.subheader("Pipeline status")
    state = load_json(ROOT / "outputs" / "pipeline_state.json")
    if state and state.get("steps"):
        st.dataframe(pd.DataFrame([{"step": k, "status": v.get("status"), "started": v.get("started"),
                                    "seconds": v.get("seconds")} for k, v in state["steps"].items()]),
                     width="stretch", hide_index=True)
    else:
        st.info("No pipeline step has been recorded yet.")

elif page == "Evaluation":
    st.title("Evaluation")
    sets = metric_sets()
    if not sets:
        st.info("No evaluation has finished yet.")
    names = [n for n in st.multiselect("Models", sorted(sets), default=sorted(sets))]
    subset = st.radio("Test set", ["all", "leak_free"], horizontal=True,
                      format_func=lambda s: "Full test set" if s == "all" else "Leak-free subset")
    rows = []
    for name in names:
        block = sets[name].get(subset)
        if not block or "scene_classification" not in block:
            continue
        scene, loc = block["scene_classification"], block.get("localization", {}).get("0.5", {})
        ci = block.get("scene_confidence_intervals_95", {})
        rows.append({
            "model": name, "n": block["n"],
            "accuracy": scene["accuracy"], "accuracy 95% CI": f"[{ci.get('accuracy', {}).get('low'):.3f}, {ci.get('accuracy', {}).get('high'):.3f}]" if ci.get("accuracy") else None,
            "macro-F1": scene["macro_f1"], "invalid outputs": scene["invalid_predictions"],
            "JSON parse rate": block.get("structured_output", {}).get("json_parse_rate"),
            "fire recall": block.get("fire_flag", {}).get("recall"), "fire false-positive rate": block.get("fire_flag", {}).get("false_positive_rate"),
            "smoke recall": block.get("smoke_flag", {}).get("recall"), "smoke false-positive rate": block.get("smoke_flag", {}).get("false_positive_rate"),
            "fire boxes P@0.5": loc.get("fire", {}).get("precision"), "fire boxes R@0.5": loc.get("fire", {}).get("recall"),
            "smoke boxes P@0.5": loc.get("smoke", {}).get("precision"), "smoke boxes R@0.5": loc.get("smoke", {}).get("recall"),
            "median latency s": block.get("efficiency", {}).get("latency_seconds", {}).get("median", block.get("latency_seconds", {}).get("median")),
        })
    if rows:
        st.dataframe(pd.DataFrame(rows).set_index("model"), width="stretch")
        st.caption("Box columns are precision / recall at IoU 0.5 with one-to-one matching; they are not mAP. "
                   "Latency is measured only on images generated one at a time.")
    chosen = st.selectbox("Confusion matrix", names) if names else None
    if chosen and "scene_classification" in sets[chosen].get(subset, {}):
        scene = sets[chosen][subset]["scene_classification"]
        labels = scene["confusion_matrix_labels"]
        st.subheader(f"Confusion matrix: {chosen}")
        st.dataframe(pd.DataFrame(scene["confusion_matrix_rows_truth_cols_pred"], index=labels, columns=labels),
                     width="stretch")
        st.caption("Rows are the true scene, columns the predicted scene. 'invalid' means the output did not follow the JSON schema.")

elif page == "Experiments":
    st.title("Paired comparisons")
    reports = sorted((ROOT / "outputs" / "reports").glob("comparison_*_vs_*_test.json"))
    if not reports:
        st.info("No paired comparison has been run yet.")
    for path in reports:
        report = load_json(path)
        st.subheader(f"{report['a']}  vs  {report['b']}   ({report['n']} images)")
        rows = []
        for subset in ("all", "leak_free"):
            block = report.get(subset)
            if not block:
                continue
            for metric, values in block["paired_bootstrap"].items():
                if isinstance(values, dict):
                    rows.append({"test set": subset, "metric": metric,
                                 "difference (A - B)": values["difference_a_minus_b"],
                                 "95% low": values["ci95_low"], "95% high": values["ci95_high"],
                                 "interval excludes 0": values["ci_excludes_zero"]})
            rows.append({"test set": subset, "metric": "McNemar exact p (accuracy)", "difference (A - B)": block["mcnemar_exact_p"],
                         "95% low": None, "95% high": None,
                         "interval excludes 0": f"A-only {block['correct_a_only']} / B-only {block['correct_b_only']}"})
        st.dataframe(pd.DataFrame(rows).set_index(["test set", "metric"]), width="stretch")
        st.caption("A difference is only described as real when its 95% interval excludes zero.")
    leak = sorted((ROOT / "outputs" / "reports").glob("leak_inflation_*.json"))
    for path in leak:
        report = load_json(path)
        st.subheader(f"Leak inflation: {report['clean_model']} vs {report['leaky_model']}")
        rows = []
        for group, block in report["groups"].items():
            acc = block["clean_minus_leaky"]["accuracy"]
            rows.append({"group": group, "n": block["n"], "event-split model accuracy": block["clean"]["accuracy"],
                         "folder-split model accuracy": block["leaky"]["accuracy"],
                         "difference (95% CI)": f"{acc['difference_a_minus_b']:+.4f} [{acc['ci95_low']:+.4f}, {acc['ci95_high']:+.4f}]",
                         "McNemar p": block["mcnemar_exact_p"]})
        st.dataframe(pd.DataFrame(rows).set_index("group"), width="stretch")

elif page == "Predictions":
    st.title("Prediction browser")
    files = sorted(PREDICTIONS.glob("*_test.jsonl"))
    if not files:
        st.info("No predictions saved yet.")
    else:
        name = st.selectbox("Prediction set", [f.name.removesuffix("_test.jsonl") for f in files])
        records = {json.loads(l)["image"]: json.loads(l) for l in
                   (ROOT / "data" / "processed" / "test.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()}
        rows = [json.loads(l) for l in (PREDICTIONS / f"{name}_test.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        st.caption(f"{len(rows):,} saved predictions. Each one is an AI prediction that requires human verification.")
        frame = pd.DataFrame([{"image": r["image"], "schema valid": r["schema_valid"],
                              "predicted scene": r["answer"].get("scene_label") if r["schema_valid"] else "invalid",
                              "objects": len(r["answer"]["objects"]) if r["schema_valid"] and isinstance(r["answer"].get("objects"), list) else None,
                              "seconds": r["seconds"] if r.get("mode", "single") == "single" and r["seconds"] < 600 else None} for r in rows])
        if st.checkbox("Show only outputs that do not follow the schema"):
            frame = frame[~frame["schema valid"]]
        st.dataframe(frame, width="stretch", hide_index=True)
        picked = st.text_input("Image path from the table (for example images/train/AoF00032.jpg)")
        if picked in {r["image"] for r in rows}:
            row = next(r for r in rows if r["image"] == picked)
            left, right = st.columns([3, 2])
            image_path = ROOT / "dfire" / row["image"]
            if image_path.is_file():
                from PIL import Image, ImageDraw

                with Image.open(image_path) as source:
                    image = source.convert("RGB")
                draw = ImageDraw.Draw(image)
                if row["schema_valid"] and isinstance(row["answer"].get("objects"), list):
                    for obj in row["answer"]["objects"]:
                        box = obj.get("bbox_xywh_normalized")
                        if isinstance(box, list) and len(box) == 4:
                            x, y, w, h = box
                            draw.rectangle([(x - w / 2) * image.width, (y - h / 2) * image.height,
                                            (x + w / 2) * image.width, (y + h / 2) * image.height],
                                           outline=(255, 90, 0) if obj.get("class") == "fire" else (120, 150, 200), width=3)
                draw.rectangle([0, 0, image.width, 22], fill=(0, 0, 0))
                draw.text((5, 5), "AI PREDICTION - REQUIRES HUMAN VERIFICATION", fill=(255, 200, 0))
                left.image(image, caption=f"Model prediction: {row['image']}", width="stretch")
            right.markdown("**Ground truth (from the annotations)**")
            right.code(records[picked]["messages"][1]["content"][0]["text"] if picked in records else "not found", language="json")
            right.markdown("**Model output**")
            right.code(row["output_text"], language="json")
            right.write(f"Schema valid: **{row['schema_valid']}**   |   new tokens: {row['new_tokens']}")

elif page == "Report and figures":
    st.title("Report and figures")
    if REPORT.is_file():
        st.markdown(REPORT.read_text(encoding="utf-8"))
        st.download_button("Download summary (Markdown)", REPORT.read_text(encoding="utf-8"), file_name="summary.md")
    else:
        st.info("No report built yet. Run scripts/build_report.py.")
    pictures = sorted(FIGURES.glob("*.png"))
    if pictures:
        st.subheader("Figures")
        for picture in pictures:
            st.image(str(picture), caption=picture.name)
    tables = ROOT / "outputs" / "report" / "tables"
    for table in sorted(tables.glob("*.csv")) if tables.is_dir() else []:
        st.download_button(f"Download {table.name}", table.read_text(encoding="utf-8"), file_name=table.name, key=table.name)
