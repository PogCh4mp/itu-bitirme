"""The paper (ACCEE 2027) page of the dashboard: fruit ID -> 6 conditions x 4 angles, no prediction shown.

Called from app.py when the sidebar's project switch is on "paper"; everything it needs is passed in, so app.py stays the
only Streamlit entry point. Files and log: see paper.py.
"""

from pathlib import Path

from PIL import Image

from fruitqc_engine import center_square
from paper import ANGLES, PAPER_BACKGROUNDS, PAPER_LIGHTS, PaperLog, parse_fruit_id
from sources import camera_settings_label, sharpness


def run(st, t, n, choice, img_html, live_worker, load_bundle, camera_colour_controls, args):
    ss = st.session_state
    log = PaperLog(args.paper_captures)
    worker = live_worker()

    with st.sidebar:
        st.caption(t("paper_tagline"))
        with st.expander(t("conditions"), expanded=True):
            st.caption(t("paper_conditions_help"))
            light = choice(st.radio, "paper_light", t("light"), PAPER_LIGHTS)
            background = choice(st.radio, "paper_background", t("background"), PAPER_BACKGROUNDS)
            capturer = st.text_input(t("paper_capturer"), "yaman", key="paper_capturer")
        source = st.text_input(t("camera_source"), args.source, help=t("camera_source_help"), key="source")
        swap_rb = st.checkbox(t("swap_rb"), False, help=t("swap_rb_help"), key="swap_rb")
        restart = st.button(t("restart_camera"), help=t("restart_camera_help"))
        cam = camera_colour_controls(worker)

    worker.update_settings(swap_rb=swap_rb, threads=args.threads, check_unfamiliar=False,
                           colour_gains=cam["colour_gains"], exposure_value=cam["exposure_value"],
                           lens_position=cam["lens_position"])
    from streamlit.runtime.scriptrunner import get_script_run_ctx

    viewer_id = get_script_run_ctx().session_id
    worker.heartbeat(viewer_id, analyze=False)  # frames only: the model never runs in this mode
    if (not worker.running and worker.error is None) or restart:
        worker.start(load_bundle(args.bundle), source)
        if restart:
            st.rerun()

    st.title(t("paper_title"))
    st.caption(t("paper_intro"))

    raw = st.text_input(t("paper_fruit_id"), key="paper_fid", help=t("paper_fruit_id_help"), placeholder="AP01")
    fid = fruit = None
    if raw.strip():
        try:
            fid, fruit = parse_fruit_id(raw)
        except ValueError:
            st.error(t("paper_bad_id", id=raw))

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
        if fid:
            nxt = log.next_angle(fid, light, background)
            st.markdown(f"**{fid}** · {n(fruit)} · {light} {n(light)} · {background} {n(background)}")
            angle = st.selectbox(t("paper_angle"), list(range(1, ANGLES + 1)), index=(nxt or ANGLES) - 1,
                                 key=f"paper_angle_{fid}_{light}_{background}_{nxt}",
                                 help=t("paper_angle_help"))
            label = t("paper_capture", k=angle, n=ANGLES) if nxt else t("paper_retake", k=angle)
            if st.button(label, type="primary", width="stretch", disabled=not worker.running):
                frame = worker.latest_frame()
                if frame is None:
                    st.warning(t("no_frame"))
                else:
                    rel = log.save(frame, fid, light, background, angle, capturer=capturer,
                                   camera=source + camera_settings_label(cam))
                    st.toast(t("paper_saved", path=rel.name))
                    st.rerun()
            # No span warning on the page (Yaman, 20 Dec): a fruit's photos may spread over days; the progress table and
            # capture_log.csv keep the dates for the labellers.
            done = log.done(fid)
            grid = "| | " + " | ".join(PAPER_BACKGROUNDS) + " |\n|---|---|---|\n" + "\n".join(
                f"| {lt} | " + " | ".join(
                    ("✅" if len(done.get((lt, bg), ())) == ANGLES else f"{len(done.get((lt, bg), ()))}/{ANGLES}")
                    + (" ◀" if (lt, bg) == (light, background) else "") for bg in PAPER_BACKGROUNDS) + " |"
                for lt in PAPER_LIGHTS)
            st.markdown(grid)
            if nxt is None:
                st.success(t("paper_condition_done"))
        else:
            st.info(t("paper_need_id"))
        st.markdown(t("paper_tips"))

    with st.expander(t("paper_progress"), expanded=False):
        prog = log.progress()
        if not prog:
            st.caption(t("paper_empty"))
        else:
            total = ANGLES * len(PAPER_LIGHTS) * len(PAPER_BACKGROUNDS)
            st.markdown("| ID | | | first | last |\n|---|---|---|---|---|\n" + "\n".join(
                f"| {k} | {n(p['fruit'])} | {p['taken']}/{total} | {p['first']} | {p['last']} |" for k, p in prog.items()))
            st.caption(t("paper_folder", folder=Path(args.paper_captures).resolve()))
        if log.csv_path.exists():
            st.download_button(t("download_log"), log.csv_path.read_bytes(), "capture_log.csv", "text/csv")
