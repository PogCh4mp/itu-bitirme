"""Grad-CAM ısı haritaları ve maske içi enerji oranı (RQ3).

Maske içi enerji oranı = (ısı haritasının meyve maskesi içindeki toplamı) / (ısı haritasının toplamı).
1'e yakınsa model meyveye, 0'a yakınsa arka plana bakıyor demektir.
Maske için CSV'de 'mask_relpath' sütunu olmalı (beyaz = meyve, siyah = arka plan; aynı kök klasöre göreli).

Kullanım:
    python src/gradcam.py --model runs/fruitq/best.keras --csv data/pi_index.csv --root data/pi_raw \
        --out-dir results/gradcam_pi --n-overlays 24
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import keras
import numpy as np
import pandas as pd
import tensorflow as tf
from PIL import Image

from common import FRUITS, IMG_SIZE, QUALITIES, center_square_crop
from data import load_batch
from schedules import load_trained
from model import last_conv_layer_name

HEADS = {"fruit": FRUITS, "quality": QUALITIES}


def make_grad_model(model: keras.Model, head: str, layer_name: str | None = None) -> keras.Model:
    """Çıkışlar: son evrişim katmanı, başlığın logitleri (yoksa olasılıkları), başlığın olasılıkları."""
    layer_name = layer_name or last_conv_layer_name(model)
    names = {l.name for l in model.layers}
    score_layer = f"{head}_logits" if f"{head}_logits" in names else head
    if score_layer == head:
        print(f"UYARI: '{head}_logits' katmanı yok (eski model); Grad-CAM olasılık üzerinden alınıyor.")
    return keras.Model(model.inputs, [model.get_layer(layer_name).output, model.get_layer(score_layer).output,
                                      model.get_layer(head).output])


def gradcam(grad_model: keras.Model, images: np.ndarray, class_idx: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """images: (N, 224, 224, 3) 0-255. Döndürür: (ısı haritaları N x 224 x 224, 0-1), tahmin olasılıkları.

    Gradyan, seçilen sınıfın LOGİTİNE göre alınır (Selvaraju vd. 2017: softmax öncesi skor).
    """
    x = tf.convert_to_tensor(images, tf.float32)
    with tf.GradientTape() as tape:
        conv, logits, probs = grad_model(x, training=False)
        idx = tf.argmax(probs, axis=1) if class_idx is None else tf.convert_to_tensor(class_idx)
        score = tf.gather(logits, idx, axis=1, batch_dims=1)
    grads = tape.gradient(score, conv)
    weights = tf.reduce_mean(grads, axis=(1, 2))
    cam = tf.nn.relu(tf.reduce_sum(conv * weights[:, None, None, :], axis=-1))
    cam = cam / (tf.reduce_max(cam, axis=(1, 2), keepdims=True) + 1e-8)
    cam = tf.image.resize(cam[..., None], (IMG_SIZE, IMG_SIZE), method="bilinear")[..., 0]
    return cam.numpy(), probs.numpy()


def mask_energy_ratio(cam: np.ndarray, mask: np.ndarray) -> float:
    total = float(cam.sum())
    return float((cam * mask).sum() / total) if total > 0 else float("nan")


def load_mask(path: Path) -> np.ndarray:
    m = center_square_crop(Image.open(path).convert("L")).resize((IMG_SIZE, IMG_SIZE), Image.NEAREST)
    return (np.asarray(m) > 127).astype(np.float32)


def overlay(img: np.ndarray, cam: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    heat = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)[..., ::-1]
    return np.uint8((1 - alpha) * img + alpha * heat)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--csv", required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--n-overlays", type=int, default=24, help="Kaydedilecek örnek görsel sayısı")
    ap.add_argument("--batch", type=int, default=16)
    args = ap.parse_args()

    out = Path(args.out_dir)
    (out / "overlays").mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(args.csv).reset_index(drop=True)
    root = Path(args.root)
    model = load_trained(args.model)
    layer = last_conv_layer_name(model)
    print(f"Grad-CAM katmanı: {layer}")
    grad_models = {h: make_grad_model(model, h, layer) for h in HEADS}
    has_mask = "mask_relpath" in df.columns

    records = []
    for start in range(0, len(df), args.batch):
        part = df.iloc[start:start + args.batch]
        imgs = load_batch([str(root / p) for p in part["relpath"]])
        cams = {h: gradcam(gm, imgs) for h, gm in grad_models.items()}
        for k, (i, row) in enumerate(part.iterrows()):
            rec = {"relpath": row["relpath"]}
            for h, (cam, probs) in cams.items():
                rec[f"pred_{h}"] = HEADS[h][int(probs[k].argmax())]
                if has_mask and isinstance(row["mask_relpath"], str):
                    rec[f"mask_energy_{h}"] = mask_energy_ratio(cam[k], load_mask(root / row["mask_relpath"]))
            records.append(rec)
            if i < args.n_overlays:
                panels = [imgs[k].astype(np.uint8)] + [overlay(imgs[k], cams[h][0][k]) for h in HEADS]
                Image.fromarray(np.concatenate(panels, axis=1)).save(
                    out / "overlays" / f"{i:04d}_{Path(row['relpath']).stem}.jpg", quality=90)

    res = pd.DataFrame(records)
    res.to_csv(out / "gradcam_records.csv", index=False)
    if has_mask:
        for h in HEADS:
            col = f"mask_energy_{h}"
            if col in res:
                print(f"{h:8s} başlığı ortalama maske içi enerji oranı: {res[col].mean():.3f} (n={res[col].notna().sum()})")
    print(f"Yazıldı: {out} (soldan sağa: görüntü | meyve başlığı | kalite başlığı)")


if __name__ == "__main__":
    main()
