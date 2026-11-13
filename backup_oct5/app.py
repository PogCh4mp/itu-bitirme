"""FruitQC dashboard — real-time fruit type + quality grading with dual Grad-CAM explanations.

    streamlit run app.py -- --bundle ./bundle [--source auto|picamera|webcam|folder:PATH] [--threads N]
"""

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import streamlit as st
from PIL import Image, ImageOps

from fruitqc_engine import QUALITY_HELP, Bundle, Engine, analyze
from sources import LiveWorker


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", default="bundle", help="bundle folder or fruitqc_bundle.zip from the training notebook")
    ap.add_argument("--source", default="auto", help="auto | picamera | webcam[:index] | folder:PATH")
    ap.add_argument("--threads", type=int, default=None, help="ONNX Runtime threads (default: CPU cores - 1)")
    ap.add_argument("--captures", default="captures", help="where 'Collect field images' saves frames")
    return ap.parse_known_args(sys.argv[1:])[0]


ARGS = parse_args()
METHODS = {"gradcam": "Grad-CAM", "gradcampp": "Grad-CAM++"}
COLORS = {"ACCEPT": "#1a7f37", "INSPECT": "#b26a00", "REJECT": "#c62828", "UNCERTAIN": "#6b7280"}
QUALITY_COLORS = {"good": "#1a7f37", "mixed": "#b26a00", "bad": "#c62828"}

st.set_page_config(page_title="FruitQC", page_icon="🍎", layout="wide")
st.markdown("""
<style>
.block-container {padding-top: 2rem;}
.fq-card {border-radius: 10px; padding: 14px 16px; background: rgba(128,128,128,0.08); margin-bottom: 12px;}
.fq-action {font-size: clamp(1.05rem, 2.1vw, 1.9rem); font-weight: 700; letter-spacing: 0.04em; line-height: 1.1; white-space: nowrap;}
.fq-line {display: flex; flex-wrap: wrap; align-items: baseline; column-gap: 8px; margin-top: 6px; font-size: clamp(0.9rem, 1.2vw, 1.05rem);}
.fq-k {opacity: 0.65; min-width: 3.6em;}
.fq-v {font-weight: 600; text-transform: capitalize;}
.fq-p {margin-left: auto; font-variant-numeric: tabular-nums; opacity: 0.8;}
.fq-help {font-size: 0.85rem; opacity: 0.7; margin-top: 8px;}
.fq-title {font-size: 0.8rem; text-transform: uppercase; letter-spacing: 0.06em; opacity: 0.6; margin: 10px 0 4px;}
.fq-row {display: grid; grid-template-columns: minmax(0, auto) minmax(24px, 1fr) auto; align-items: center; gap: 8px; font-size: 0.85rem;}
.fq-row span:first-child {text-transform: capitalize;}
.fq-track {height: 8px; border-radius: 4px; background: rgba(128,128,128,0.2); overflow: hidden;}
.fq-fill {height: 100%; border-radius: 4px;}
.fq-num {text-align: right; font-variant-numeric: tabular-nums;}
.fq-meta {font-size: 0.8rem; opacity: 0.65; margin-top: 10px;}
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_bundle(path):
    return Bundle(path)


@st.cache_resource
def load_engine(path, variant, threads):
    return Engine(load_bundle(path), variant, threads)


@st.cache_resource
def live_worker():
    return LiveWorker()  # one camera per device, shared by every open browser tab


def bars(title, names, probs, colors=None):
    rows = "".join(
        f'<div class="fq-row"><span>{n}</span><div class="fq-track"><div class="fq-fill" '
        f'style="width:{p * 100:.1f}%;background:{(colors or {}).get(n, "#4c78a8")}"></div></div>'
        f'<span class="fq-num">{p:.0%}</span></div>'
        for n, p in zip(names, probs))
    return f'<div class="fq-title">{title}</div>{rows}'


def render(result, bundle, meta=""):
    d = result.decision
    color = COLORS[d.action]
    cols = st.columns([1.15, 1, 1, 1], gap="small")  # verdict first: on a phone the columns stack
    cols[1].image(result.image, caption="What the model sees (centre crop)", output_format="JPEG")
    if result.fruit_overlay is not None:
        cols[2].image(result.fruit_overlay, caption=f"Fruit evidence → {d.fruit}", output_format="JPEG")
        cols[3].image(result.quality_overlay, caption=f"Quality evidence → {d.quality}", output_format="JPEG")
    help_text = ("Low confidence — show one fruit (or one batch) clearly, centred, well lit."
                 if d.uncertain else f"{d.quality.capitalize()}: {QUALITY_HELP[d.quality]}.")
    cols[0].markdown(
        f'<div class="fq-card" style="border-left: 6px solid {color}">'
        f'<div class="fq-action" style="color:{color}">{d.action}</div>'
        f'<div class="fq-line"><span class="fq-k">Fruit</span><span class="fq-v">{d.fruit}</span><span class="fq-p">{d.fruit_conf:.0%}</span></div>'
        f'<div class="fq-line"><span class="fq-k">Quality</span><span class="fq-v">{d.quality}</span><span class="fq-p">{d.quality_conf:.0%}</span></div>'
        f'<div class="fq-help">{help_text}</div></div>'
        + bars("Fruit", bundle.fruits, result.fruit_probs)
        + bars("Quality", bundle.qualities, result.quality_probs, QUALITY_COLORS)
        + f'<div class="fq-meta">model {result.infer_ms:.0f} ms · heatmaps {result.explain_ms:.0f} ms{meta}</div>',
        unsafe_allow_html=True)


def save_capture(result, fruit, quality, variant):
    folder = Path(ARGS.captures) / f"{fruit}_{quality}"
    folder.mkdir(parents=True, exist_ok=True)
    stem = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    result.crop.save(folder / f"{stem}.jpg", quality=95)
    d = result.decision
    (folder / f"{stem}.json").write_text(json.dumps({
        "true": {"fruit": fruit, "quality": quality},
        "predicted": {"fruit": d.fruit, "quality": d.quality, "confidence": d.confidence, "uncertain": d.uncertain},
        "variant": variant,
    }, indent=2))
    return folder / f"{stem}.jpg"


# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("🍎 FruitQC")
    st.caption("Multi-task fruit sorting with explainable AI on the edge")
    bundle_path = st.text_input("Model bundle", ARGS.bundle, help="Folder or fruitqc_bundle.zip from the training notebook")
    try:
        bundle = load_bundle(bundle_path)
    except Exception as e:
        st.error(f"Can't load the model bundle: {e}")
        st.stop()
    names = bundle.explainable_variants()
    variant = st.selectbox(
        "Model", names, index=names.index(bundle.recommended) if bundle.recommended in names else 0,
        format_func=lambda n: f"{n}{' ★' if n == bundle.recommended else ''} · {bundle.variants[n]['size_mb']:.1f} MB · "
                              f"{bundle.variants[n]['test']['exact_match']:.1%}",
        help="★ recommended (fastest variant within 1 point of the full model). "
             "Size of the ONNX file · test accuracy with fruit and quality both right.")
    v = bundle.variants[variant]
    method = st.radio("Heatmap method", list(METHODS), format_func=METHODS.get, horizontal=True)
    alpha = st.slider("Heatmap opacity", 0.0, 1.0, 0.45, 0.05)
    min_conf = st.slider("Uncertain below", 0.0, 1.0, float(v["min_confidence"]), 0.01,
                         help="Joint confidence p(fruit) × p(quality). The default was calibrated on the validation set.")
    mode = st.radio("Input", ["Live camera", "Upload images", "Browser snapshot"])

st.title("Fruit type & quality grading")
st.caption("Shared lightweight backbone with two heads (fruit · quality). The heatmaps show which pixels drove each "
           "decision (warm = strong evidence), computed in closed form from the model's features — no gradients needed.")

# ---------------------------------------------------------------- live camera
if mode == "Live camera":
    worker = live_worker()
    with st.sidebar:
        source = st.text_input("Camera source", ARGS.source,
                               help="auto (Pi Camera, else webcam) · picamera · webcam · webcam:1 · folder:/path/to/images")
        smoothing = st.slider("Smoothing", 0.0, 0.95, 0.6, 0.05,
                              help="Averages predictions over frames so the label doesn't flicker. 0 = off.")
        swap_rb = st.checkbox("Swap red/blue", False, help="Tick if colours look wrong (e.g. oranges look blue).")
    worker.update_settings(variant=variant, method=method, alpha=alpha, min_confidence=min_conf,
                           smoothing=smoothing, swap_rb=swap_rb, threads=ARGS.threads)

    b1, b2, _ = st.columns([1, 1, 6])
    if b1.button("▶ Start", disabled=worker.running, type="primary", width="stretch"):
        worker.start(bundle, source)
        st.rerun()
    if b2.button("■ Stop", disabled=not worker.running, width="stretch"):
        worker.stop()
        st.rerun()

    @st.fragment(run_every=0.25 if worker.running else None)
    def live_view():
        if worker.error:
            st.error(worker.error)
        snap = worker.snapshot()
        if snap is None:
            st.info("Starting the camera…" if worker.running else "Press **Start** to begin live grading.")
            return
        meta = f" · {snap['fps']:.1f} FPS · {snap['source']}" + ("" if worker.running else " · stopped")
        render(snap["result"], bundle, meta)

    live_view()

    with st.sidebar.expander("Collect field images"):
        st.caption("Save frames from your own camera setup with their true label, then run "
                   "`python benchmark.py --field captures` to measure real-world accuracy.")
        true_fruit = st.selectbox("True fruit", bundle.fruits)
        true_quality = st.selectbox("True quality", bundle.qualities)
        if st.button("Save current frame", disabled=not worker.running):
            snap = worker.snapshot()
            if snap is not None:
                st.toast(f"Saved {save_capture(snap['result'], true_fruit, true_quality, snap['variant'])}")

# ---------------------------------------------------------------- still images
else:
    engine = load_engine(bundle_path, variant, ARGS.threads)
    if mode == "Upload images":
        files = st.file_uploader("Fruit photos", type=["jpg", "jpeg", "png", "webp", "bmp"], accept_multiple_files=True)
        images = [(f.name, ImageOps.exif_transpose(Image.open(f)).convert("RGB")) for f in files or []]
    else:
        st.caption("Uses this browser's camera — works on the Pi's own screen (localhost) or over HTTPS.")
        pic = st.camera_input("Take a photo")
        images = [("snapshot", Image.open(pic).convert("RGB"))] if pic else []
    for name, img in images:
        st.subheader(name)
        render(analyze(engine, img, method, alpha, min_conf), bundle)

# ---------------------------------------------------------------- model card
with st.expander("About this model"):
    t = v["test"]
    st.markdown(
        f"**{v['title']}** · {v['precision'].upper()} · {v['params'] / 1e6:.2f} M parameters · "
        f"{v['macs'] / 1e9:.3f} G MACs · {v['size_mb']:.1f} MB\n\n"
        f"Leak-free test set{' (measured on ' + bundle.device_eval['device'] + ')' if bundle.device_eval else ''}: "
        f"fruit macro-F1 **{t['fruit_macro_f1']:.3f}**, quality macro-F1 **{t['quality_macro_f1']:.3f}**, "
        f"both right **{t['exact_match']:.1%}**, bad-fruit recall **{t['bad_recall']:.1%}**, "
        f"good↔bad swaps **{t['good_bad_swap']:.2%}**.\n\n"
        "**Actions:** ACCEPT = good · INSPECT = mixed batch (good and bad together) · REJECT = bad · "
        "UNCERTAIN = confidence below the threshold.")
