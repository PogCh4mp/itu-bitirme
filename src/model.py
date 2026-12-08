"""Modeller.

fruitq        : FruitQ-GradeX'teki çok başlıklı CNN'in yeniden uygulaması (makale Tablo II).
mobilenetv3s  : ImageNet ön eğitimli MobileNetV3-Small omurgası + aynı iki başlık (hafif).
efficientnetb3: ImageNet ön eğitimli EfficientNetB3 omurgası + aynı iki başlık (ağır; LNNS bölümündeki omurga).

Tüm modellerin girişi 224x224x3, float32 ve 0-255 aralığındadır. Ölçekleme modelin içindedir,
böylece Pi tarafında ayrı bir normalizasyon gerekmez.

YENİDEN UYGULAMA VARSAYIMLARI (Ladin'in kontrol etmesi gerekenler):
  - Evrişim katmanlarında bias yok (BatchNorm izlediği için). Makale bu ayrıntıyı vermiyor.
  - Tüm evrişimler 3x3, stride 1, padding "same" (Tablo II'deki çıkış boyutlarıyla tutarlı).
  - Her blok: Conv -> BN -> ReLU -> MaxPool(2x2). Son blok çıkışı 14x14x256, ardından GAP.
  - Dense(512, ReLU) + L2(0.01) + Dropout(0.5), ardından iki başlık (4 ve 2 sınıf): logit katmanı + ayrı softmax.
  - Girdi [0, 1] aralığına modelin içindeki Rescaling katmanıyla ölçeklenir (makale: "scaled to [0, 1]").
"""
from __future__ import annotations

import keras
from keras import layers, regularizers

from common import FRUITS, IMG_SIZE, QUALITIES

BACKBONES = ("fruitq", "mobilenetv3s", "efficientnetb3")


def _heads(x, num_fruits: int, num_quality: int):
    x = layers.Dense(512, activation="relu", kernel_regularizer=regularizers.l2(0.01), name="shared_dense")(x)
    x = layers.Dropout(0.5, name="shared_dropout")(x)
    # Logit katmanı ayrı, softmax ayrı: Grad-CAM gradyanı logitten alınır (softmax'tan alınırsa emin tahminlerde
    # gradyan ~0'a iner ve diğer sınıfların payı karışır). Çıkış adları "fruit"/"quality" olarak kalır.
    fruit = layers.Activation("softmax", name="fruit")(layers.Dense(num_fruits, name="fruit_logits")(x))
    quality = layers.Activation("softmax", name="quality")(layers.Dense(num_quality, name="quality_logits")(x))
    return {"fruit": fruit, "quality": quality}


def build_fruitq(num_fruits: int = len(FRUITS), num_quality: int = len(QUALITIES), img_size: int = IMG_SIZE):
    inp = keras.Input((img_size, img_size, 3), name="image")
    x = layers.Rescaling(1.0 / 255, name="rescale_0_1")(inp)
    for i, filters in enumerate((32, 64, 128, 256), start=1):
        x = layers.Conv2D(filters, 3, strides=1, padding="same", use_bias=False, name=f"conv{i}")(x)
        x = layers.BatchNormalization(name=f"bn{i}")(x)
        x = layers.ReLU(name=f"relu{i}")(x)
        x = layers.MaxPooling2D(2, name=f"pool{i}")(x)
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    return keras.Model(inp, _heads(x, num_fruits, num_quality), name="fruitq_gradex_reimpl")


def build_pretrained(backbone: str, weights: str | None = "imagenet",
                     num_fruits: int = len(FRUITS), num_quality: int = len(QUALITIES), img_size: int = IMG_SIZE):
    inp = keras.Input((img_size, img_size, 3), name="image")
    if backbone == "mobilenetv3s":
        base = keras.applications.MobileNetV3Small(
            include_top=False, weights=weights, input_tensor=inp, include_preprocessing=True)
    elif backbone == "efficientnetb3":
        base = keras.applications.EfficientNetB3(include_top=False, weights=weights, input_tensor=inp)
    else:
        raise ValueError(backbone)
    # Küçük veri setinde BatchNorm istatistiklerini ImageNet'te bırakmak daha kararlı
    for layer in base.layers:
        if isinstance(layer, layers.BatchNormalization):
            layer.trainable = False
    x = layers.GlobalAveragePooling2D(name="gap")(base.output)
    return keras.Model(inp, _heads(x, num_fruits, num_quality), name=f"{backbone}_multitask")


def build_model(backbone: str, weights: str | None = "imagenet"):
    if backbone == "fruitq":
        return build_fruitq()
    return build_pretrained(backbone, weights=weights)


def last_conv_layer_name(model: keras.Model) -> str:
    """Grad-CAM için GAP'tan önceki son 4 boyutlu çıkış veren katmanı bulur."""
    gap_seen = False
    for layer in reversed(model.layers):
        if layer.name == "gap":
            gap_seen = True
            continue
        if gap_seen and len(layer.output.shape) == 4 and not isinstance(layer, layers.MaxPooling2D):
            return layer.name
    raise ValueError("Son evrişim katmanı bulunamadı")


if __name__ == "__main__":
    m = build_fruitq()
    m.summary()
    print("Grad-CAM katmanı:", last_conv_layer_name(m))
