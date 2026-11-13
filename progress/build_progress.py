"""Build progress/progress.html: one self-contained page (images embedded) with the project's status,
key results and figures. Re-run after new results arrive:

    .venv/bin/python progress/build_progress.py
"""

import base64
import io
import json
from datetime import date
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "runs/v1/bundle/report/figures"
OUT = Path(__file__).with_name("progress.html")


def img(name, width=1500):
    im = Image.open(FIG / name).convert("RGB")
    im.thumbnail((width, width * 3))
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=86)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def table(head, rows, bold=()):
    th = "".join(f"<th>{h}</th>" for h in head)
    body = ""
    for r in rows:
        cls = ' class="hl"' if r[0] in bold else ""
        body += f"<tr{cls}>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>"
    return f"<div class='scroll'><table><thead><tr>{th}</tr></thead><tbody>{body}</tbody></table></div>"


bundle = json.loads((ROOT / "runs/v1/bundle/bundle.json").read_text())
dev = json.loads((ROOT / "runs/v1/bundle/device_eval.json").read_text())["test"]

# ---- numbers (all from files produced by the runs; nothing typed by hand except the Pi table, see below)
exp = bundle["experiments"]
rows_models = []
for key, name in [("effnet_lite0", "EfficientNet-Lite0"), ("mobilenetv3", "MobileNetV3-Large"),
                  ("paper_cnn", "FruitQ-GradeX CNN (paper, re-implemented)"),
                  ("paper_cnn_random", "FruitQ-GradeX CNN, random split (paper's protocol)")]:
    r = exp[key]
    t, ci = r["test"], r["test_ci95"]
    rows_models.append([name, f"{r['params'] / 1e6:.2f} M", f"{r['macs'] / 1e9:.2f} G",
                        f"{t['fruit_macro_f1']:.3f}", f"{t['quality_macro_f1']:.3f}",
                        f"{t['exact_match']:.1%} <span class='ci'>[{ci['exact_match'][0]:.1%}, {ci['exact_match'][1]:.1%}]</span>",
                        f"{t['bad_recall']:.1%}"])

rows_compress = []
for v in bundle["variants"]:
    if v["experiment"] == "mobilenetv3_p30" or "mobilenetv3_p" in v["experiment"]:
        continue
    m = dev[v["name"]]
    rows_compress.append([v["name"], f"{v['size_mb']:.1f}", f"{v['macs'] / 1e9:.2f}", f"{m['exact_match']:.1%}",
                          f"{m['bad_recall']:.1%}"])

# Pi 5 benchmark: transcribed from the Pi's terminal on 2026-10-05, saved in runs/v1/pi5/benchmark_summary.md
pi_rows = {}
for line in (ROOT / "runs/v1/pi5/benchmark_summary.md").read_text().splitlines():
    cells = [c.strip().replace("**", "").replace(" (recommended)", "") for c in line.strip().strip("|").split("|")]
    if len(cells) >= 6 and cells[0] in dev:
        pi_rows[cells[0]] = dict(ms=float(cells[1]), fps=int(cells[3]), ram=int(cells[5]))
pi = [[f"{n} ★" if n == "effnet_lite0_int8" else n, f"{p['ms']:.1f}", f"{p['fps']}", f"{p['ram']}"] for n, p in pi_rows.items()]


def scatter():
    """Exact-match accuracy (ARM test) against model time on the Pi 5; filled = 8-bit, hollow = 32-bit."""
    W, H, L, R, T, B = 760, 420, 60, 24, 24, 92
    xs, ys = (0, 22), (86, 100)
    X = lambda v: L + (v - xs[0]) / (xs[1] - xs[0]) * (W - L - R)
    Y = lambda v: T + (ys[1] - v) / (ys[1] - ys[0]) * (H - T - B)
    fam = {"effnet": "var(--c1)", "mobilenetv3": "var(--c2)", "paper": "var(--c3)"}
    out = [f"<svg viewBox='0 0 {W} {H}' role='img' aria-label='Accuracy against speed on the Raspberry Pi 5' style='width:100%;height:auto'>"]
    for v in range(86, 101, 2):
        out.append(f"<line x1='{L}' x2='{W - R}' y1='{Y(v)}' y2='{Y(v)}' stroke='var(--line)'/><text x='{L - 8}' y='{Y(v) + 4}' text-anchor='end' font-size='11' fill='var(--mute)'>{v}%</text>")
    for v in range(0, 23, 4):
        out.append(f"<line x1='{X(v)}' x2='{X(v)}' y1='{T}' y2='{H - B}' stroke='var(--line)'/><text x='{X(v)}' y='{H - B + 16}' text-anchor='middle' font-size='11' fill='var(--mute)'>{v}</text>")
    out.append(f"<text x='{(L + W - R) / 2}' y='{H - B + 40}' text-anchor='middle' font-size='12' fill='var(--mute)'>model time per image on the Pi 5 (ms), lower is faster</text>")
    out.append(f"<text transform='translate(14 {(T + H - B) / 2}) rotate(-90)' text-anchor='middle' font-size='12' fill='var(--mute)'>both fruit and quality right (test set)</text>")
    labels = {"effnet_lite0_int8": (10, -10), "effnet_lite0_fp32": (-8, -12), "effnet_lite0_p30_int8": (0, 20), "effnet_lite0_p50_int8": (0, 20),
              "paper_cnn_int8": (-6, -12), "paper_cnn_fp32": (-8, -12), "mobilenetv3_int8": (6, 22), "mobilenetv3_fp32": (0, -12),
              "effnet_lite0_p30_fp32": (0, -12), "effnet_lite0_p50_fp32": (0, -12)}
    for name, p in pi_rows.items():
        c = fam[name.split("_")[0]]
        acc = dev[name]["exact_match"] * 100
        fill = c if name.endswith("int8") else "var(--card)"
        out.append(f"<circle cx='{X(p['ms'])}' cy='{Y(acc)}' r='7' fill='{fill}' stroke='{c}' stroke-width='2.5'><title>{name}: {acc:.1f}%, {p['ms']} ms</title></circle>")
        if name in labels:
            dx, dy = labels[name]
            out.append(f"<text x='{X(p['ms']) + dx}' y='{Y(acc) + dy}' font-size='11' fill='var(--ink)' text-anchor='middle'>{name.replace('_', ' ')}</text>")
    ly = H - 20
    for i, (lab, c) in enumerate([("EfficientNet-Lite0", "var(--c1)"), ("MobileNetV3", "var(--c2)"), ("paper's CNN", "var(--c3)")]):
        out.append(f"<circle cx='{L + 8 + i * 160}' cy='{ly}' r='6' fill='{c}'/><text x='{L + 20 + i * 160}' y='{ly + 4}' font-size='12' fill='var(--ink)'>{lab}</text>")
    out.append(f"<text x='{L + 500}' y='{ly + 4}' font-size='12' fill='var(--mute)'>filled = 8-bit · hollow = 32-bit</text></svg>")
    return "".join(out)


status = [
    ("done", "Data cleaned, near-duplicates grouped, leak-free train / val / test split (11,999 / 2,533 / 2,565 images)"),
    ("done", "Models trained: EfficientNet-Lite0, MobileNetV3, the paper's CNN, and a random-split control"),
    ("done", "Compression: 8-bit conversion and 30 % / 50 % pruning, accuracy measured on an ARM CPU"),
    ("done", "Raspberry Pi 5 install, speed and memory benchmark, live camera at 30 FPS (Oct 5)"),
    ("done", "Remote access: Tailscale installed and signed in on the Pi"),
    ("done", "Guided capture screen (preview → capture → result → continue / redo / wrong + log): built, 19 automated tests pass"),
    ("todo", "Deploy the guided screen to the Pi: <b>the Pi has been offline since Oct 9</b>"),
    ("todo", "Camera colours: the picture has a pink / magenta tint (unresolved: NoIR board? white balance?)"),
    ("todo", "Field photos from the Pi camera (about 30 per fruit × quality) and real-world accuracy"),
    ("todo", "\"No fruit\" check: the model named a wall as an apple at 93 %"),
    ("todo", "Report sections"),
]
status_html = "".join(f"<li class='{k}'><span class='dot'></span><span>{t}</span></li>" for k, t in status)

CSS = """
:root{--bg:#fbfaf7;--card:#ffffff;--ink:#1d2330;--mute:#667085;--line:#e5e2da;--acc:#1f6f5c;--hl:#eaf4f0;--todo:#b45309;--ok:#1f6f5c;--c1:#1f6f5c;--c2:#4f5bd5;--c3:#c2410c}
@media (prefers-color-scheme:dark){:root:not([data-theme=light]){--bg:#14171c;--card:#1b1f26;--ink:#e8eaee;--mute:#9aa3b2;--line:#2c323c;--acc:#5fc2a8;--hl:#1d2e2a;--todo:#f0a04b;--ok:#5fc2a8;--c1:#5fc2a8;--c2:#8e99ff;--c3:#f59e5b}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.55 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif}
main{max-width:980px;margin:0 auto;padding:28px 16px 64px}
h1{font-size:1.7rem;margin:0 0 4px}h2{font-size:1.15rem;margin:34px 0 10px}
.sub{color:var(--mute);margin:0 0 18px}
.card{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:16px 18px;margin:12px 0}
.stats{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:10px;margin:14px 0}
.stat{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:12px 14px}
.stat b{display:block;font-size:1.5rem;color:var(--acc)}.stat span{color:var(--mute);font-size:.85rem}
ul.status{list-style:none;padding:0;margin:0}ul.status li{display:flex;gap:10px;padding:6px 0;align-items:flex-start}
.dot{flex:none;width:11px;height:11px;border-radius:50%;margin-top:7px;background:var(--ok)}li.todo .dot{background:transparent;border:2px solid var(--todo)}
.scroll{overflow-x:auto}table{border-collapse:collapse;width:100%;font-size:.9rem}
th,td{text-align:left;padding:7px 10px;border-bottom:1px solid var(--line);white-space:nowrap}th{color:var(--mute);font-weight:600}
tr.hl td{background:var(--hl);font-weight:600}.ci{color:var(--mute);font-weight:400;font-size:.8rem}
figure{margin:14px 0}figure img{width:100%;height:auto;border:1px solid var(--line);border-radius:10px;background:#fff}
figcaption{color:var(--mute);font-size:.88rem;margin-top:6px}
.note{color:var(--mute);font-size:.88rem}
"""

gain = (dev["effnet_lite0_int8"]["exact_match"] - dev["paper_cnn_int8"]["exact_match"]) * 100
drop30 = (dev["effnet_lite0_int8"]["exact_match"] - dev["effnet_lite0_p30_int8"]["exact_match"]) * 100
drop50 = (dev["effnet_lite0_int8"]["exact_match"] - dev["effnet_lite0_p50_int8"]["exact_match"]) * 100
html = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>FruitQC progress</title><style>{CSS}</style></head><body><main>
<h1>FruitQC: progress</h1>
<p class="sub">Fruit type + quality grading on a Raspberry Pi 5, with Grad-CAM explanations. Status as of {date.today():%d %B %Y}.</p>

<div class="stats">
<div class="stat"><b>{dev['effnet_lite0_int8']['exact_match']:.1%}</b><span>fruit and quality both right, 8-bit model, 2,565 held-out test images</span></div>
<div class="stat"><b>{pi_rows['effnet_lite0_int8']['ms']:.1f} ms</b><span>per image on the Pi 5 ({pi_rows['effnet_lite0_int8']['fps']} FPS), 3.8 MB model</span></div>
<div class="stat"><b>30 FPS</b><span>live with the Pi camera (the camera's limit)</span></div>
<div class="stat"><b>+{gain:.1f} pts</b><span>over the paper's CNN, re-implemented on the same split ({dev['effnet_lite0_int8']['exact_match']:.1%} vs {dev['paper_cnn_int8']['exact_match']:.1%}, both 8-bit)</span></div>
</div>

<h2>Where things stand</h2>
<div class="card"><ul class="status">{status_html}</ul></div>

<h2>Models compared (leak-free test set)</h2>
{table(["Model", "Params", "Compute / image", "Fruit macro-F1", "Quality macro-F1", "Both right [95 % range]", "Bad fruit caught"], rows_models, bold=("EfficientNet-Lite0",))}
<p class="note">The paper's CNN scores almost the same on a random split (95.7 %) and on ours (95.2 %): near-duplicate photos inflate accuracy by only about half a point.
The compared fruits differ from the paper's (it used guava, no lime or pomegranate), so the numbers show the method is sound, not a like-for-like score.</p>

<h2>Compression (accuracy measured on an ARM chip, like the Pi's)</h2>
{table(["Variant", "File size (MB)", "Compute (G MACs)", "Both right", "Bad fruit caught"], rows_compress, bold=("effnet_lite0_int8",))}
<p class="note">8-bit conversion keeps accuracy ({dev['effnet_lite0_fp32']['exact_match']:.1%} → {dev['effnet_lite0_int8']['exact_match']:.1%}) at 3.5× smaller. Pruning is not free: removing 30 % of channels costs {drop30:.1f} points, 50 % costs {drop50:.1f} (8-bit models).</p>
<figure>{scatter()}<figcaption>Every variant: accuracy against speed on the Pi. The 8-bit EfficientNet-Lite0 keeps the accuracy of the full 32-bit models in about a third of the time.</figcaption></figure>

<h2>Speed on the Raspberry Pi 5 (4 threads, batch 1)</h2>
{table(["Variant", "Model time (ms)", "Frames / s", "Memory (MB)"], pi, bold=("effnet_lite0_int8 ★",))}
<p class="note">No throttling during the run; CPU 46 → 57 °C. Measured Oct 5, transcribed from the Pi's terminal; full files are on the Pi.</p>

<h2>What the model looks at</h2>
<figure><img alt="Grad-CAM gallery" src="{img('gradcam_gallery_effnet_lite0.png')}"><figcaption>Each row: the photo, the fruit heatmap, the quality heatmap, and the quality heatmap (Grad-CAM++). Red titles are mistakes. The heatmaps sit on the fruit, and on the damaged spots for bad fruit.</figcaption></figure>
<figure><img alt="Paper CNN versus ours" src="{img('gradcam_paper_vs_ours.png')}"><figcaption>The paper's network (middle) lights up image borders and background; ours (right) stays on the fruit.</figcaption></figure>
<figure><img alt="Confusion matrices" src="{img('confusion_effnet_lite0.png')}"><figcaption>Where the deployed model still makes mistakes: fruit (left), quality (middle), and all 15 combinations (right).</figcaption></figure>

<h2>Honest limits</h2>
<div class="card"><ul>
<li>All accuracy above is on the dataset's own photos. How it does on <b>your</b> camera is unmeasured until the field photos are collected.</li>
<li>The model has no "no fruit" option and knows only the 5 fruits (apple, banana, lime, orange, pomegranate).</li>
<li>The Pi camera is fixed-focus and shows a colour tint that needs fixing before the field test.</li>
</ul></div>
</main></body></html>"""

OUT.write_text(html, encoding="utf-8")
print(f"wrote {OUT} ({OUT.stat().st_size / 1e6:.1f} MB)")
