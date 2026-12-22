"""FruitQC dashboard — real-time fruit type + quality grading with dual Grad-CAM explanations.

    streamlit run app.py -- --bundle ./bundle [--source auto|picamera|webcam|folder:PATH] [--threads N] [--lang en|tr]
"""

import argparse
import base64
import io
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import streamlit as st
from PIL import Image, ImageOps

import i18n
from fruitqc_engine import Bundle, Engine, analyze, center_square
from guided import BACKGROUNDS, LIGHTS, OTHER, SessionLog
from sources import LiveWorker, camera_settings_label, load_camera_settings, save_camera_settings, sharpness


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", default="bundle", help="bundle folder or fruitqc_bundle.zip from the training notebook")
    ap.add_argument("--source", default="auto", help="auto | picamera | webcam[:index] | folder:PATH")
    ap.add_argument("--threads", type=int, default=None, help="ONNX Runtime threads (default: CPU cores - 1)")
    ap.add_argument("--captures", default="captures", help="where 'Collect field images' saves frames")
    ap.add_argument("--project", default=os.environ.get("FRUITQC_PROJECT", "thesis"), choices=["thesis", "paper"],
                    help="which project the dashboard starts in (also FRUITQC_PROJECT in local.env)")
    ap.add_argument("--paper-captures", default="captures_paper", help="where the paper mode saves its field set")
    ap.add_argument("--lang", default=os.environ.get("FRUITQC_LANG", i18n.DEFAULT), choices=list(i18n.LANGUAGES),
                    help="language the dashboard starts in (also FRUITQC_LANG in local.env)")
    return ap.parse_known_args(sys.argv[1:])[0]


ARGS = parse_args()
PROJECTS = ["thesis", "paper"]
MODES = ["Guided capture", "Live camera", "Upload images", "Browser snapshot"]  # internal keys, shown translated
METHODS = {"gradcam": "Grad-CAM", "gradcampp": "Grad-CAM++"}
COLORS = {"ACCEPT": "#1a7f37", "INSPECT": "#b26a00", "REJECT": "#c62828", "UNCERTAIN": "#6b7280", "UNFAMILIAR": "#6d4ccf"}
QUALITY_COLORS = {"good": "#1a7f37", "mixed": "#b26a00", "bad": "#c62828"}

st.set_page_config(page_title="FruitQC", page_icon="🍎", layout="wide")
st.markdown("""
<style>
.block-container {padding-top: 2rem;}
.fq-card {border-radius: 10px; padding: 14px 16px; background: rgba(128,128,128,0.08); margin-bottom: 12px;}
.fq-action {font-size: clamp(1.3rem, 2.4vw, 2.1rem); font-weight: 700; letter-spacing: 0.04em; line-height: 1.1;}
.fq-line {display: flex; flex-wrap: wrap; align-items: baseline; column-gap: 8px; margin-top: 6px; font-size: clamp(0.95rem, 1.3vw, 1.1rem);}
.fq-k {opacity: 0.65; min-width: 3.6em;}
.fq-v {font-weight: 600; text-transform: capitalize;}
.fq-p {margin-left: auto; font-variant-numeric: tabular-nums; opacity: 0.8;}
.fq-help {font-size: 0.9rem; opacity: 0.75; margin-top: 8px;}
.fq-title {font-size: 0.8rem; text-transform: uppercase; letter-spacing: 0.06em; opacity: 0.6; margin: 10px 0 4px;}
.fq-row {display: grid; grid-template-columns: minmax(0, auto) minmax(24px, 1fr) auto; align-items: center; gap: 8px; font-size: 0.9rem;}
.fq-row span:first-child {text-transform: capitalize;}
.fq-track {height: 9px; border-radius: 4px; background: rgba(128,128,128,0.2); overflow: hidden;}
.fq-fill {height: 100%; border-radius: 4px;}
.fq-num {text-align: right; font-variant-numeric: tabular-nums;}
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


# ---------------------------------------------------------------- language
with st.sidebar:
    st.header("🍎 FruitQC")
    LANG = st.radio("Language / Dil", list(i18n.LANGUAGES), index=list(i18n.LANGUAGES).index(ARGS.lang),
                    format_func=i18n.LANGUAGES.get, horizontal=True, key="lang", label_visibility="collapsed")


def t(key, **kw):
    return i18n.text(LANG, key, **kw)


def tq(bundle, key):
    """Text that explains the quality classes: models since run v2 have no *mixed* class."""
    return t(key if "mixed" in bundle.qualities else f"{key}_2")


def n(key):
    return i18n.name(LANG, key)


def choice(widget, name, label, options, default=None, **kw):
    """A radio / selectbox whose option labels are translated. The browser keeps the old option labels when only the
    format_func changes, so the widget's key includes the language (a new widget per language) and the chosen value is
    remembered under a language-independent name instead."""
    ss = st.session_state
    options = list(options)
    current = ss.get(f"val_{name}", options[0] if default is None else default)
    key = f"{name}_{LANG}"
    kw.setdefault("format_func", n)
    return widget(label, options, index=options.index(current) if current in options else 0, key=key,
                  on_change=lambda: ss.__setitem__(f"val_{name}", ss[key]), **kw)


def bars(title, names, probs, colors=None):
    rows = "".join(
        f'<div class="fq-row"><span>{n(x)}</span><div class="fq-track"><div class="fq-fill" '
        f'style="width:{p * 100:.1f}%;background:{(colors or {}).get(x, "#4c78a8")}"></div></div>'
        f'<span class="fq-num">{p:.0%}</span></div>'
        for x, p in zip(names, probs))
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
    """Result screen: the three pictures across the full width, then the verdict card next to the probability bars,
    then one small line of technical details. On a phone the columns stack in this order."""
    d = result.decision
    color = COLORS[d.action]
    pics = st.columns(3, gap="small")
    pics[0].markdown(img_html(result.image, t("what_model_sees")), unsafe_allow_html=True)
    if result.fruit_overlay is not None:
        pics[1].markdown(img_html(result.fruit_overlay, t("fruit_evidence", x=n(d.fruit))), unsafe_allow_html=True)
        pics[2].markdown(img_html(result.quality_overlay, t("quality_evidence", x=n(d.quality))), unsafe_allow_html=True)
    help_text = (t("help_unfamiliar") if d.unfamiliar else tq(bundle, "help_uncertain") if d.uncertain else t(f"help_{d.quality}"))
    card, probs = st.columns([1, 1.3], gap="medium")
    card.markdown(
        f'<div class="fq-card" style="border-left: 6px solid {color}">'
        f'<div class="fq-action" style="color:{color}">{n(d.action)}</div>'
        f'<div class="fq-line"><span class="fq-k">{t("fruit")}</span><span class="fq-v">{n(d.fruit)}</span><span class="fq-p">{d.fruit_conf:.0%}</span></div>'
        f'<div class="fq-line"><span class="fq-k">{t("quality")}</span><span class="fq-v">{n(d.quality)}</span><span class="fq-p">{d.quality_conf:.0%}</span></div>'
        f'<div class="fq-help">{help_text}</div></div>', unsafe_allow_html=True)
    probs.markdown(bars(t("fruit"), bundle.fruits, result.fruit_probs)
                   + bars(t("quality"), bundle.qualities, result.quality_probs, QUALITY_COLORS), unsafe_allow_html=True)
    limit = bundle.unfamiliar.get(result_variant, {}).get("threshold")  # shown so the limit can be judged in the field
    unfamiliar_meta = (t("meta_unfamiliar", score=d.unfamiliar_score, limit=limit)
                       if d.unfamiliar_score is not None and limit is not None else "")
    st.caption(t("meta", infer=result.infer_ms, explain=result.explain_ms) + unfamiliar_meta + meta)


def camera_colour_controls(worker):
    """Expander "Colour & exposure" (shared by both projects). camera.json next to app.py holds the fixed white balance
    and exposure, kept across restarts and shared by every tab. Returns the current settings."""
    cam = load_camera_settings()
    with st.expander(t("camera_colour"), expanded=False):
        gains = cam["colour_gains"]
        st.caption(t("wb_fixed", r=gains[0], b=gains[1]) if gains else t("wb_auto"))
        can_calibrate = hasattr(worker, "request_white_calibration")  # an old worker cached before an update has no such method
        if not can_calibrate:
            st.warning(t("restart_needed"))
        # not disabled while the camera is stopped: on the first page load this button is drawn before the camera starts
        if st.button(t("calibrate_white"), help=t("calibrate_white_help"), disabled=not can_calibrate, width="stretch"):
            res = {"error": t("camera_not_running")} if not worker.running else None
            if res is None:
                worker.request_white_calibration()
                res = worker.wait_white_calibration()
            if "gains" in res:
                cam = load_camera_settings()
                cam["colour_gains"] = res["gains"]
                save_camera_settings(cam)
                st.toast(t("calibrated_toast", r=res["gains"][0], b=res["gains"][1]))
                st.rerun()
            st.warning(t("calib_error", error=res["error"]))
        if st.button(t("wb_auto_button"), help=t("wb_auto_button_help"), disabled=gains is None or not can_calibrate,
                     width="stretch"):
            cam = load_camera_settings()
            cam["colour_gains"] = None
            save_camera_settings(cam)
            st.rerun()
        # The camera is shared by every tab: the file is the truth. A tab writes it only when its own slider is moved,
        # and a tab whose slider is stale (another tab or the phone changed it) is pulled to the file's value.
        ss_ = st.session_state
        if ss_.get("exposure_file") != cam["exposure_value"]:
            ss_["exposure_file"] = ss_["exposure_value"] = cam["exposure_value"]

        def exposure_moved():
            cam_now = load_camera_settings()
            cam_now["exposure_value"] = float(ss_["exposure_value"])
            save_camera_settings(cam_now)
            ss_["exposure_file"] = cam_now["exposure_value"]

        st.slider(t("exposure"), -2.0, 2.0, step=0.25, help=t("exposure_help"), key="exposure_value",
                  on_change=exposure_moved, disabled=not can_calibrate)
        # ---- focus: the camera stays in one place, so one fixed lens position fits every fruit at that distance
        st.markdown(f"**{t('focus')}**")
        motor = getattr(worker, "focus_range", None)
        if not motor:
            st.caption(t("focus_fixed_help"))
        else:
            lens = cam["lens_position"]
            st.caption(t("focus_manual", d=lens, cm=100 / lens if lens else float("inf")) if lens is not None
                       else t("focus_auto"))
            if st.button(t("focus_sweep"), help=t("focus_sweep_help"), width="stretch", disabled=not worker.running):
                with st.spinner(t("focus_sweeping")):
                    worker.request_focus_sweep()
                    res = worker.wait_focus_sweep()
                if "lens_position" in res:
                    cam = load_camera_settings()
                    cam["lens_position"] = res["lens_position"]
                    save_camera_settings(cam)
                    st.toast(t("focus_done", d=res["lens_position"]))
                    st.rerun()
                st.warning(t("calib_error", error=res["error"]))
            if st.button(t("focus_auto_button"), width="stretch", disabled=lens is None):
                cam = load_camera_settings()
                cam["lens_position"] = None
                save_camera_settings(cam)
                st.rerun()
        if getattr(worker, "warning", None):
            st.warning(t("camera_warning", warning=worker.warning))
    return cam


# ---------------------------------------------------------------- project switch
with st.sidebar:
    PROJECT = choice(st.radio, "project", t("project"), PROJECTS, default=ARGS.project, help=t("project_help"))
if PROJECT == "paper":
    import paper_page  # noqa: E402  (draws the whole paper page, then stops the script)

    paper_page.run(st, t, n, choice, img_html, live_worker, load_bundle, camera_colour_controls, ARGS)
    st.stop()

# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.caption(t("tagline"))
    mode = choice(st.radio, "mode", t("input"), MODES, help=t("input_help"))
    camera_box = st.container()  # camera source + capture conditions go here (filled below, only in the camera modes)
    with st.expander(t("model_settings"), expanded=False):
        bundle_path = st.text_input(t("bundle"), ARGS.bundle, help=t("bundle_help"), key="bundle_path")
        try:
            bundle = load_bundle(bundle_path)
        except Exception as e:
            st.error(t("bundle_error", error=e))
            st.stop()
        names = bundle.explainable_variants()
        variant = choice(
            st.selectbox, "variant", t("model"), names, default=bundle.recommended if bundle.recommended in names else None,
            format_func=lambda x: f"{x}{' ★' if x == bundle.recommended else ''} · {bundle.variants[x]['size_mb']:.1f} MB · "
                                  f"{bundle.variants[x]['test']['exact_match']:.1%}",
            help=t("model_help"))
        v = bundle.variants[variant]
        method = choice(st.radio, "method", t("heatmap_method"), METHODS, format_func=METHODS.get, horizontal=True)
        alpha = st.slider(t("heatmap_opacity"), 0.0, 1.0, 0.45, 0.05, key="alpha")
        min_conf = st.slider(t("uncertain_below"), 0.0, 1.0, float(v["min_confidence"]), 0.01, help=t("uncertain_help"),
                             key="min_conf")
        has_unfamiliar = variant in bundle.unfamiliar
        check_unfamiliar = st.checkbox(t("flag_unfamiliar"), has_unfamiliar, disabled=not has_unfamiliar, key="check_unfamiliar",
                                       help=t("flag_unfamiliar_help") if has_unfamiliar else t("flag_unfamiliar_off"))

st.title(t("title"))

# ---------------------------------------------------------------- camera modes (shared settings)
if mode in ("Guided capture", "Live camera"):
    worker = live_worker()
    with camera_box:
        with st.expander(t("conditions"), expanded=True):
            st.caption(t("conditions_help"))
            session = st.text_input(t("session"), datetime.now().strftime("%Y-%m-%d"), help=t("session_help"), key="session")
            light = choice(st.selectbox, "light", t("light"), LIGHTS)
            background = choice(st.selectbox, "background", t("background"), BACKGROUNDS)
        source = st.text_input(t("camera_source"), ARGS.source, help=t("camera_source_help"), key="source")
        smoothing = (st.slider(t("smoothing"), 0.0, 0.95, 0.6, 0.05, help=t("smoothing_help"), key="smoothing")
                     if mode == "Live camera" else 0.0)
        swap_rb = st.checkbox(t("swap_rb"), False, help=t("swap_rb_help"), key="swap_rb")
        restart = st.button(t("restart_camera"), help=t("restart_camera_help")) if mode == "Guided capture" else False
        cam = camera_colour_controls(worker)
    conditions = dict(session=session, light=light, background=background, camera=source + camera_settings_label(cam),
                      mode=mode.lower().replace(" ", "_"))
    log = SessionLog(ARGS.captures, bundle.fruits, bundle.qualities)
    worker.update_settings(variant=variant, method=method, alpha=alpha, min_confidence=min_conf, smoothing=smoothing,
                           swap_rb=swap_rb, threads=ARGS.threads, check_unfamiliar=check_unfamiliar,
                           colour_gains=cam["colour_gains"], exposure_value=cam["exposure_value"],
                           lens_position=cam["lens_position"])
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
    if restart:
        worker.start(bundle, source)
        st.rerun()

    def finish(decision, **labels):
        log.record(ss.gc_id, ss.gc_result, ss.gc_variant, decision, meta=ss.gc_conditions, **labels)
        ss.gc_phase, ss.gc_result, ss.gc_id = "preview", None, None

    s_ = log.summary()
    st.caption(t("log_line", name=Path(ARGS.captures).name, **{k: s_[k] for k in ("captures", "accepted", "corrected", "retaken")})
               + (t("log_exact", exact=s_["exact"], labelled=s_["labelled"]) if s_["labelled"] else ""))

    if ss.gc_phase == "preview":
        st.subheader(t("step1"))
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
                    st.info(t("starting_camera"))
                    return
                st.markdown(img_html(center_square(Image.fromarray(frame)).resize((384, 384)), quality=72), unsafe_allow_html=True)
                st.caption(t("preview_caption") + " · " + t("sharpness_now", s=sharpness(frame)))

            preview()
        with right:
            if st.button(t("capture"), type="primary", width="stretch", disabled=not worker.running):
                frame = worker.latest_frame()
                if frame is None:
                    st.warning(t("no_frame"))
                else:
                    result = analyze(load_engine(bundle_path, variant, ARGS.threads), frame, method, alpha, min_conf,
                                     check_unfamiliar=check_unfamiliar)
                    ss.update(gc_phase="result", gc_result=result, gc_id=log.new_capture(result, frame), gc_variant=variant,
                              gc_conditions=conditions)  # conditions as they were at capture time
                    st.rerun()
            st.markdown(tq(bundle, "tips"))

    elif ss.gc_phase == "result":
        result = ss.gc_result
        uncertain = result.decision.uncertain or result.decision.unfamiliar
        st.subheader(t("step2"))
        render(result, bundle, f" · {ss.gc_variant}", ss.gc_variant)
        st.markdown(f"**{t('is_right')}**")
        b1, b2, b3 = st.columns(3)
        if b1.button(t("btn_continue"), type="secondary" if uncertain else "primary", width="stretch", help=t("btn_continue_help")):
            finish("accepted")
            st.rerun()
        if b2.button(t("btn_redo"), type="primary" if uncertain else "secondary", width="stretch", help=t("btn_redo_help")):
            finish("retaken")
            st.rerun()
        if b3.button(t("btn_wrong"), width="stretch", help=t("btn_wrong_help")):
            ss.gc_phase = "label"
            st.rerun()
        st.caption(t("after_unfamiliar") if result.decision.unfamiliar else t("after_uncertain") if uncertain else t("after_ok"))

    else:  # label
        result = ss.gc_result
        d = result.decision
        st.subheader(t("step3"))
        c1, c2 = st.columns([1, 1.4])
        c1.image(result.image, caption=t("model_said", fruit=n(d.fruit), quality=n(d.quality)), output_format="JPEG")
        fruit_options = bundle.fruits + [OTHER]
        with c2.form("gc_label"):
            true_fruit = st.selectbox(t("true_fruit"), fruit_options, index=fruit_options.index(d.fruit), format_func=n)
            true_quality = st.selectbox(t("true_quality"), bundle.qualities, index=bundle.qualities.index(d.quality),
                                        format_func=n, help=tq(bundle, "true_quality_help"))
            saved = st.form_submit_button(t("save_label"), type="primary")
        if saved:
            finish("corrected", true_fruit=true_fruit, true_quality=true_quality)
            st.rerun()
        if c2.button(t("back")):
            ss.gc_phase = "result"
            st.rerun()

    with st.sidebar.expander(t("photos_log")):
        counts = log.field_counts()
        st.caption(t("per_class"))
        st.markdown("| | " + " | ".join(n(q) for q in bundle.qualities) + " |\n|---|" + "---|" * len(bundle.qualities) + "\n"
                    + "\n".join(f"| {n(f)} | " + " | ".join(str(counts[f"{f}_{q}"]) for q in bundle.qualities) + " |"
                                for f in bundle.fruits))
        sessions = log.sessions()
        if sessions:
            st.caption(t("per_session") + " · ".join(f"{k}: {c}" for k, c in sorted(sessions.items())))
        if orphans := log.orphans():
            st.caption(t("orphans", n=len(orphans)))
        if log.csv_path.exists():
            st.download_button(t("download_log"), log.csv_path.read_bytes(), "session_log.csv", "text/csv")

# ---------------------------------------------------------------- live camera
if mode == "Live camera":
    b1, b2, _ = st.columns([1, 1, 6])
    if b1.button(t("start"), disabled=worker.running, type="primary", width="stretch"):
        worker.start(bundle, source)
        st.rerun()
    if b2.button(t("stop"), disabled=not worker.running, width="stretch"):
        if worker.other_viewers(viewer_id):
            st.warning(t("other_tab"))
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
            st.info(t("starting_camera") if worker.running else t("press_start"))
            return
        meta = f" · {snap['fps']:.1f} FPS · {snap['source']}" + ("" if worker.running else t("stopped"))
        render(snap["result"], bundle, meta, snap["variant"])

    live_view()

    with st.sidebar.expander(t("collect")):
        st.caption(t("collect_help"))
        true_fruit = choice(st.selectbox, "live_true_fruit", t("true_fruit"), bundle.fruits)
        true_quality = choice(st.selectbox, "live_true_quality", t("true_quality"), bundle.qualities)
        if st.button(t("save_frame"), disabled=not worker.running):
            snap = worker.snapshot()
            if snap is not None and snap["result"] is not None:
                r, d = snap["result"], snap["result"].decision
                cid = log.new_capture(r, snap["frame"])
                right = (d.fruit, d.quality) == (true_fruit, true_quality)
                log.record(cid, r, snap["variant"], "accepted" if right else "corrected", true_fruit=true_fruit,
                           true_quality=true_quality, meta=conditions)
                st.toast(t("saved_toast", id=cid, fruit=n(true_fruit), quality=n(true_quality))
                         + ("" if right else t("saved_toast_wrong", fruit=n(d.fruit), quality=n(d.quality))))

# ---------------------------------------------------------------- still images
if mode in ("Upload images", "Browser snapshot"):
    engine = load_engine(bundle_path, variant, ARGS.threads)
    if mode == "Upload images":
        files = st.file_uploader(t("upload"), type=["jpg", "jpeg", "png", "webp", "bmp"], accept_multiple_files=True)
        images = [(f.name, ImageOps.exif_transpose(Image.open(f)).convert("RGB")) for f in files or []]
    else:
        st.caption(t("browser_caption"))
        pic = st.camera_input(t("take_photo"))
        images = [("snapshot", Image.open(pic).convert("RGB"))] if pic else []
    for name, img in images:
        st.subheader(name)
        render(analyze(engine, img, method, alpha, min_conf, check_unfamiliar=check_unfamiliar), bundle, "", variant)

# ---------------------------------------------------------------- model card
with st.expander(t("about")):
    tv = v["test"]
    st.markdown(
        t("about_intro") + "\n\n"
        + t("about_model", title=v["title"], precision=v["precision"].upper(), params=v["params"] / 1e6, macs=v["macs"] / 1e9,
            size=v["size_mb"]) + "\n\n"
        + t("about_test", device=t("about_device", device=bundle.device_eval["device"]) if bundle.device_eval else "",
            fruit_f1=tv["fruit_macro_f1"], quality_f1=tv["quality_macro_f1"], exact=tv["exact_match"],
            bad_recall=tv["bad_recall"], swap=tv["good_bad_swap"]) + "\n\n"
        + tq(bundle, "about_actions"))
