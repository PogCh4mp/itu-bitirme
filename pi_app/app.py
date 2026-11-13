"""FruitQC dashboard — real-time fruit type + quality grading with dual Grad-CAM explanations.

    streamlit run app.py -- --bundle ./bundle [--source auto|picamera|webcam|folder:PATH] [--threads N]
"""

import argparse
import base64
import io
import sys
import time
from datetime import datetime
from pathlib import Path

import streamlit as st
from PIL import Image, ImageOps

from fruitqc_engine import QUALITY_HELP, UNFAMILIAR_HELP, Bundle, Engine, analyze, center_square
from guided import BACKGROUNDS, LIGHTS, OTHER, SessionLog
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
COLORS = {"ACCEPT": "#1a7f37", "INSPECT": "#b26a00", "REJECT": "#c62828", "UNCERTAIN": "#6b7280", "UNFAMILIAR": "#6d4ccf"}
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


def img_html(image, caption="", quality=78):
    """An <img> with the JPEG embedded in the page itself. st.image() serves each frame as a separate media file; on a slow
    link (Tailscale, hotspot) the browser aborts every request when the next frame arrives, so a refreshing picture stays blank."""
    im = image if isinstance(image, Image.Image) else Image.fromarray(image)
    buf = io.BytesIO()
    im.convert("RGB").save(buf, "JPEG", quality=quality)
    src = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()
    cap = f'<div style="font-size:0.8rem;opacity:0.65;text-align:center;margin-top:4px">{caption}</div>' if caption else ""
    return f'<div style="margin-bottom:6px"><img src="{src}" style="width:100%;height:auto;border-radius:8px;display:block"/>{cap}</div>'


def render(result, bundle, meta="", result_variant=None):
    d = result.decision
    color = COLORS[d.action]
    cols = st.columns([1.15, 1, 1, 1], gap="small")  # verdict first: on a phone the columns stack
    cols[1].markdown(img_html(result.image, "What the model sees (centre crop)"), unsafe_allow_html=True)
    if result.fruit_overlay is not None:
        cols[2].markdown(img_html(result.fruit_overlay, f"Fruit evidence → {d.fruit}"), unsafe_allow_html=True)
        cols[3].markdown(img_html(result.quality_overlay, f"Quality evidence → {d.quality}"), unsafe_allow_html=True)
    help_text = (UNFAMILIAR_HELP if d.unfamiliar
                 else "Low confidence — show one fruit (or one batch) clearly, centred, well lit."
                 if d.uncertain else f"{d.quality.capitalize()}: {QUALITY_HELP[d.quality]}.")
    limit = bundle.unfamiliar.get(result_variant, {}).get("threshold")  # shown so the limit can be judged in the field
    unfamiliar_meta = (f" · unfamiliarity {d.unfamiliar_score:.2f} (limit {limit:.2f})"
                       if d.unfamiliar_score is not None and limit is not None else "")
    cols[0].markdown(
        f'<div class="fq-card" style="border-left: 6px solid {color}">'
        f'<div class="fq-action" style="color:{color}">{d.action}</div>'
        f'<div class="fq-line"><span class="fq-k">Fruit</span><span class="fq-v">{d.fruit}</span><span class="fq-p">{d.fruit_conf:.0%}</span></div>'
        f'<div class="fq-line"><span class="fq-k">Quality</span><span class="fq-v">{d.quality}</span><span class="fq-p">{d.quality_conf:.0%}</span></div>'
        f'<div class="fq-help">{help_text}</div></div>'
        + bars("Fruit", bundle.fruits, result.fruit_probs)
        + bars("Quality", bundle.qualities, result.quality_probs, QUALITY_COLORS)
        + f'<div class="fq-meta">model {result.infer_ms:.0f} ms · heatmaps {result.explain_ms:.0f} ms{unfamiliar_meta}{meta}</div>',
        unsafe_allow_html=True)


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
    has_unfamiliar = variant in bundle.unfamiliar
    check_unfamiliar = st.checkbox(
        "Flag unfamiliar images", has_unfamiliar, disabled=not has_unfamiliar,
        help=("Says UNFAMILIAR instead of naming a fruit when the picture doesn't look like anything the model was trained on "
              "(empty table, wall, chart). The limit was set so that about 1 % of real fruit photos get flagged."
              if has_unfamiliar else "This bundle has no unfamiliar.json (run fit_unfamiliar.py), so the check is off."))
    mode = st.radio("Input", ["Guided capture", "Live camera", "Upload images", "Browser snapshot"],
                    help="Guided capture: preview → capture → result → continue / redo / correct. "
                         "Live camera: grades every frame continuously.")

st.title("Fruit type & quality grading")
st.caption("Shared lightweight backbone with two heads (fruit · quality). The heatmaps show which pixels drove each "
           "decision (warm = strong evidence), computed in closed form from the model's features — no gradients needed.")

# ---------------------------------------------------------------- camera modes (shared settings)
if mode in ("Guided capture", "Live camera"):
    worker = live_worker()
    with st.sidebar:
        source = st.text_input("Camera source", ARGS.source,
                               help="auto (Pi Camera, else webcam) · picamera · picamera:noir (NoIR colour tuning) · webcam · webcam:1 · folder:/path/to/images")
        smoothing = (st.slider("Smoothing", 0.0, 0.95, 0.6, 0.05,
                               help="Averages predictions over frames so the label doesn't flicker. 0 = off.")
                     if mode == "Live camera" else 0.0)
        swap_rb = st.checkbox("Swap red/blue", False, help="Tick if colours look wrong (e.g. oranges look blue).")
        with st.expander("Capture conditions", expanded=False):
            st.caption("Written into the log with every photo. Photos of one session are kept together when the model "
                       "is fine-tuned, so start a new session name when you change place, light or day.")
            conditions = dict(
                session=st.text_input("Session", datetime.now().strftime("%Y-%m-%d"), help="e.g. 2026-11-20 kitchen"),
                light=st.selectbox("Light", LIGHTS), background=st.selectbox("Background", BACKGROUNDS),
                camera=source, mode=mode.lower().replace(" ", "_"))
    log = SessionLog(ARGS.captures, bundle.fruits, bundle.qualities)
    worker.update_settings(variant=variant, method=method, alpha=alpha, min_confidence=min_conf, smoothing=smoothing,
                           swap_rb=swap_rb, threads=ARGS.threads, check_unfamiliar=check_unfamiliar)
    # The camera is one worker shared by every open browser tab. Each tab says what it needs on every refresh: the guided
    # screen only needs frames (the model runs when you press Capture), the live screen needs the model on every frame.
    from streamlit.runtime.scriptrunner import get_script_run_ctx

    viewer_id = get_script_run_ctx().session_id
    worker.heartbeat(viewer_id, analyze=(mode == "Live camera"))

# ---------------------------------------------------------------- guided capture
if mode == "Guided capture":
    ss = st.session_state
    ss.setdefault("gc_phase", "preview")  # preview -> result -> (label ->) preview

    if not worker.running and worker.error is None:
        worker.start(bundle, source)  # the camera starts by itself in this mode
    if st.sidebar.button("↻ Restart camera", help="Use after changing the camera source or if the picture froze."):
        worker.start(bundle, source)
        st.rerun()

    def finish(decision, **labels):
        log.record(ss.gc_id, ss.gc_result, ss.gc_variant, decision, meta=ss.gc_conditions, **labels)
        ss.gc_phase, ss.gc_result, ss.gc_id = "preview", None, None

    s_ = log.summary()
    st.caption(f"Log ({Path(ARGS.captures).name}/session_log.csv): {s_['captures']} photos · ✅ {s_['accepted']} confirmed · "
               f"✏️ {s_['corrected']} corrected · 🔁 {s_['retaken']} retaken"
               + (f" · {s_['exact']:.0%} of {s_['labelled']} labelled photos fully right" if s_["labelled"] else ""))

    if ss.gc_phase == "preview":
        st.subheader("1 · Place the fruit, then press Capture")
        left, right = st.columns([1.5, 1])
        with left:
            @st.fragment(run_every=0.3 if worker.running else None)
            def preview():
                worker.heartbeat(viewer_id, analyze=False)
                if worker.error:
                    st.error(worker.error)
                    return
                frame = worker.latest_frame()
                if frame is None:
                    st.info("Starting the camera…")
                    return
                st.markdown(img_html(center_square(Image.fromarray(frame)).resize((384, 384)), quality=72), unsafe_allow_html=True)
                st.caption("Live preview — this centre square is what the model will see")

            preview()
        with right:
            if st.button("📸 Capture", type="primary", width="stretch", disabled=not worker.running):
                frame = worker.latest_frame()
                if frame is None:
                    st.warning("No camera frame yet — wait a second and try again.")
                else:
                    result = analyze(load_engine(bundle_path, variant, ARGS.threads), frame, method, alpha, min_conf,
                                     check_unfamiliar=check_unfamiliar)
                    ss.update(gc_phase="result", gc_result=result, gc_id=log.new_capture(result, frame), gc_variant=variant,
                              gc_conditions=conditions)  # conditions as they were at capture time
                    st.rerun()
            st.markdown("**Tips**\n- One fruit, or one batch for *mixed*, centred in the square\n"
                        "- Plain background, even light\n- 25–30 cm from the lens (the camera has fixed focus)")

    elif ss.gc_phase == "result":
        result = ss.gc_result
        uncertain = result.decision.uncertain or result.decision.unfamiliar
        st.subheader("2 · Result")
        render(result, bundle, f" · {ss.gc_variant}", ss.gc_variant)
        st.markdown("**Is this result right?**")
        b1, b2, b3 = st.columns(3)
        if b1.button("✅ Continue — result is right", type="secondary" if uncertain else "primary", width="stretch"):
            finish("accepted")
            st.rerun()
        if b2.button("🔁 Redo — retake the photo", type="primary" if uncertain else "secondary", width="stretch"):
            finish("retaken")
            st.rerun()
        if b3.button("✏️ Wrong — enter the true label", width="stretch"):
            ss.gc_phase = "label"
            st.rerun()
        st.caption("The model doesn't recognise this picture. No fruit in the square? Press Redo. There is one? Press Wrong and "
                   "label it — these photos are exactly what the next training run needs." if result.decision.unfamiliar
                   else "The model isn't sure. Redo with the fruit centred and well lit, or enter the true label." if uncertain
                   else "Continue saves this photo with the predicted label (it counts as a correct result in the log).")

    else:  # label
        result = ss.gc_result
        d = result.decision
        st.subheader("3 · What is it really?")
        c1, c2 = st.columns([1, 1.4])
        c1.image(result.image, caption=f"The model said: {d.fruit} · {d.quality}", output_format="JPEG")
        fruit_options = bundle.fruits + [OTHER]
        with c2.form("gc_label"):
            true_fruit = st.selectbox("True fruit", fruit_options, index=fruit_options.index(d.fruit))
            true_quality = st.selectbox("True quality", bundle.qualities, index=bundle.qualities.index(d.quality),
                                        help="good = fresh · bad = rotten or damaged · mixed = a batch with both")
            saved = st.form_submit_button("Save label and continue", type="primary")
        if saved:
            finish("corrected", true_fruit=true_fruit, true_quality=true_quality)
            st.rerun()
        if c2.button("← Back to the result"):
            ss.gc_phase = "result"
            st.rerun()

    with st.sidebar.expander("Photos & log"):
        counts = log.field_counts()
        st.caption("Labelled photos per fruit × quality (aim for ~30 each):")
        st.markdown("| | " + " | ".join(bundle.qualities) + " |\n|---|" + "---|" * len(bundle.qualities) + "\n"
                    + "\n".join(f"| {f} | " + " | ".join(str(counts[f"{f}_{q}"]) for q in bundle.qualities) + " |"
                                 for f in bundle.fruits))
        sessions = log.sessions()
        if sessions:
            st.caption("Labelled photos per session: " + " · ".join(f"{k}: {n}" for k, n in sorted(sessions.items())))
        if orphans := log.orphans():
            st.caption(f"{len(orphans)} photo(s) in all/ never got a Continue / Redo / Wrong (tab closed) — they count nowhere.")
        if log.csv_path.exists():
            st.download_button("Download the log (CSV)", log.csv_path.read_bytes(), "session_log.csv", "text/csv")

# ---------------------------------------------------------------- live camera
if mode == "Live camera":
    b1, b2, _ = st.columns([1, 1, 6])
    if b1.button("▶ Start", disabled=worker.running, type="primary", width="stretch"):
        worker.start(bundle, source)
        st.rerun()
    if b2.button("■ Stop", disabled=not worker.running, width="stretch"):
        if worker.other_viewers(viewer_id):
            st.warning("Another browser tab is using the camera — only live grading in this tab stops.")
            worker.heartbeat(viewer_id, analyze=False)
        else:
            worker.stop()
            st.rerun()

    @st.fragment(run_every=0.4 if worker.running else None)
    def live_view():
        worker.heartbeat(viewer_id, analyze=True)
        if worker.error:
            st.error(worker.error)
        snap = worker.snapshot()
        if snap is None or snap["result"] is None:
            st.info("Starting the camera…" if worker.running else "Press **Start** to begin live grading.")
            return
        meta = f" · {snap['fps']:.1f} FPS · {snap['source']}" + ("" if worker.running else " · stopped")
        render(snap["result"], bundle, meta, snap["variant"])

    live_view()

    with st.sidebar.expander("Collect field images"):
        st.caption("Save the current frame with its true label. It goes into the same log and folders as the guided "
                   "capture screen (`benchmark.py --field captures` measures real-world accuracy on them).")
        true_fruit = st.selectbox("True fruit", bundle.fruits)
        true_quality = st.selectbox("True quality", bundle.qualities)
        if st.button("Save current frame", disabled=not worker.running):
            snap = worker.snapshot()
            if snap is not None and snap["result"] is not None:
                r, d = snap["result"], snap["result"].decision
                cid = log.new_capture(r, snap["frame"])
                right = (d.fruit, d.quality) == (true_fruit, true_quality)
                log.record(cid, r, snap["variant"], "accepted" if right else "corrected", true_fruit=true_fruit,
                           true_quality=true_quality, meta=conditions)
                st.toast(f"Saved {cid} as {true_fruit} / {true_quality}" + ("" if right else f" (model said {d.fruit} / {d.quality})"))

# ---------------------------------------------------------------- still images
if mode in ("Upload images", "Browser snapshot"):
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
        render(analyze(engine, img, method, alpha, min_conf, check_unfamiliar=check_unfamiliar), bundle, "", variant)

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
        "UNCERTAIN = confidence below the threshold · UNFAMILIAR = the picture doesn't look like any fruit the model knows.")
