"""Ortak sabitler ve yardımcı fonksiyonlar.

Bütün betikler bu dosyadaki sınıf sıralarını kullanır. Sırayı değiştirmeyin:
eğitilmiş modellerin çıkış indeksleri buna bağlıdır.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
from PIL import Image

# Modelin 4 meyvesi (sıra sabit). 8 Aralık kararı: FruitQ-GradeX'teki guava yerine nar, çünkü saha setinde
# guava yok, nar var. Armut eğitim dışı (görülmemiş meyve).
FRUITS = ["apple", "banana", "orange", "pomegranate"]
# 0 = kötü, 1 = iyi (FruitQ-GradeX: "0 = Low quality, 1 = High quality")
QUALITIES = ["bad", "good"]
IMG_SIZE = 224

# FruitNet'te bulunan bütün meyveler (indeksleme sırasında tanınır)
FRUITNET_FRUITS = ["apple", "banana", "guava", "lime", "orange", "pomegranate"]

# Pi setinde kullanılan meyve kimliği önekleri. Armut FruitNet'te yok:
# eğitimde kullanılmaz, "görülmemiş meyve" sınaması olarak test edilir.
ID_PREFIX_TO_FRUIT = {
    "AP": "apple",
    "BN": "banana",
    "OR": "orange",
    "PR": "pear",
    "PG": "pomegranate",
}

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def center_square_crop(img: Image.Image) -> Image.Image:
    """Görüntünün ortasından kare keser (kare görüntüde değişiklik yapmaz)."""
    w, h = img.size
    s = min(w, h)
    left = (w - s) // 2
    top = (h - s) // 2
    return img.crop((left, top, left + s, top + s))


def load_image(path: str | os.PathLike, size: int = IMG_SIZE) -> np.ndarray:
    """Görüntüyü RGB, ortadan kare kesilmiş, size x size, float32 ve 0-255 aralığında döndürür.

    Model girişleri 0-255 aralığındadır; ölçekleme modelin içinde yapılır.
    Eğitim (tf.data) ile Pi tarafı aynı ön işlemeyi kullanmalıdır.
    """
    img = Image.open(path).convert("RGB")
    img = center_square_crop(img).resize((size, size), Image.BILINEAR)
    return np.asarray(img, dtype=np.float32)


def fruit_from_id(fruit_id: str) -> str:
    """'AP01' -> 'apple'. Bilinmeyen önekte hata verir."""
    prefix = fruit_id.strip().upper()[:2]
    if prefix not in ID_PREFIX_TO_FRUIT:
        raise ValueError(
            f"Bilinmeyen meyve kimliği öneki: {fruit_id!r}. "
            f"Geçerli önekler: {sorted(ID_PREFIX_TO_FRUIT)}"
        )
    return ID_PREFIX_TO_FRUIT[prefix]


def save_json(obj, path: str | os.PathLike) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def load_json(path: str | os.PathLike):
    with open(path, encoding="utf-8") as f:
        return json.load(f)
