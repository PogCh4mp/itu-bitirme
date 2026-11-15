# Appendix C. Dashboard screens

All screens were taken on the development laptop with the same application that runs on the Raspberry Pi, using the
folder camera source (FruitNet test images and one frame without fruit) instead of the Pi camera, light theme, English
interface; the sidebar's language switch gives the same screens in Turkish.

![Figure C.1 — Guided capture, step 1: live preview of the square the model will see, the Capture button, and the
capture conditions (session, light, background) in the sidebar.](figures/screens/c1_guided_preview.jpg)

![Figure C.2 — Guided capture, step 2: result for a mixed orange batch (INSPECT).](figures/screens/c2_result_inspect.jpg)

![Figure C.3 — Guided capture, step 3: after *Wrong*, the operator enters the true fruit and quality; the capture is
logged as corrected and filed under its true class.](figures/screens/c3_label_form.jpg)

![Figure C.4 — A frame without fruit is reported UNFAMILIAR.](figures/screens/c4_result_unfamiliar.jpg)

![Figure C.5 — Live camera mode: every frame is graded with temporal smoothing (here 0.6); the caption shows the model
and heatmap times, the energy score, the frame rate and the source.](figures/screens/c5_live_accept.jpg)
