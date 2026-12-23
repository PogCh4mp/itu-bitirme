# M4'teki Claude oturumu için: tez eğitimi (v2)

Bu Mac Özgün Hoca'nın Mac mini M4'ü (16 GB). Kullanıcı Yaman; öğrenci, Türkçe ve sade yaz. Görev: Colab yerine burada
`training/train_fruitqc.py` ile v2 eğitimini çalıştırmak ve sonucu paketlemek. Bu depodaki `CLAUDE.md` projenin genel notudur;
Pi, saha çekimi ve tez metni bu oturumun işi değil.

Eğitilenler: E1–E4 (EfficientNet-Lite0, MobileNetV3-Large, FruitQ-GradeX CNN iki bölmeyle) ve %30 / %50 budanmış iki model.
Kapsam: elma, muz, portakal, nar × iyi / kötü. 15 yanlış etiketi betik kendisi düzeltir.

## Kurallar

- Bildiriye ait `~/bitirme`, `~/Desktop/bildiri`, `~/Desktop/fruitpi_kit_v2` klasörlerine ve `meyve` conda ortamına dokunma.
- Eğitim kodunu, ayarları veya veriyi değiştirme. Hata çıkarsa tam hata metnini Yaman'a göster, çözümü öner, onayını bekle.
- Commit, push yok. Hiçbir dosyayı silme. Parola veya token isteme, girme.
- Uyku ayarı gibi sistem ayarlarını değiştirme; `caffeinate` yeterli.
- Aynı anda ikinci bir eğitim başlatma. Önce bak: `pgrep -fl "train_fruitqc|m4_train|train.py"`. Çalışan varsa Yaman'a sor.
- Eğitim Colab'da da başlatıldıysa Yaman'a hangisinin süreceğini sor.

## 1. Veri

`fruitnet_clean.zip` depoda yok; Yaman kendi Mac'inden getirir (genelde `~/Desktop`). Doğrula ve aç (depo kökünde):

```bash
shasum -a 256 ~/Desktop/fruitnet_clean.zip
unzip -q ~/Desktop/fruitnet_clean.zip -d data
```

Beklenen SHA-256: `ee39ffb12c355c8fc52087a6851cb5bc85fb87d48add970c921d7e7f3553a014`. Tutmuyorsa kopya bozuk, devam etme.
Sonunda `data/fruitnet_clean/manifest.csv` bulunmalı. En az 10 GB boş disk olsun (`df -h ~`).

## 2. Ortam

```bash
conda create -y -n tez python=3.11
conda run -n tez pip install torch torchvision timm onnx onnxruntime onnxscript torch-pruning pandas scikit-learn matplotlib pillow
conda run -n tez python -c "import torch, timm, onnxruntime; print(torch.__version__, torch.backends.mps.is_available())"
```

Son satır `True` vermeli. PyTorch, Claude'un sandbox'ında `Xbyak_aarch64 ... internal error` ile çöker: bu kurulum hatası
değil. Python komutlarını sandbox dışında çalıştırmak için Yaman'dan izin iste; olmazsa komutu Terminal'de Yaman çalıştırsın.

## 3. Kısa deneme

```bash
cd training && FRUITQC_SMOKE=1 conda run --no-capture-output -n tez python -u train_fruitqc.py
```

`device: mps` yazmalı ve hatasız bitmeli (`runs/v2-smoke/`). Doğruluklar anlamsızdır, raporlama. İlk çalıştırma ImageNet
ağırlıklarını indirir, internet gerekir.

## 4. Asıl eğitim

Pencere kapansa da sürsün diye arka planda (`training/` içinde). `FRUITQC_SMOKE` tanımlı olmasın:

```bash
PY="$(conda run -n tez which python)"; mkdir -p ../runs
(trap '' HUP; unset FRUITQC_SMOKE; exec caffeinate -is "$PY" -u train_fruitqc.py) < /dev/null >> ../runs/m4_v2.log 2>&1 &
```

"Başladı" demeden önce `runs/m4_v2.log` içinde şunları gör: `smoke: False`, `device: mps`, 13992 görüntü ve bu tablo:

| | train | val | test |
|---|---:|---:|---:|
| apple good | 786 | 168 | 180 |
| apple bad | 771 | 220 | 150 |
| banana good | 798 | 138 | 192 |
| banana bad | 769 | 163 | 155 |
| orange good | 863 | 176 | 177 |
| orange bad | 795 | 155 | 209 |
| pomegranate good | 4135 | 875 | 930 |
| pomegranate bad | 817 | 179 | 191 |

Sayılar farklıysa durdur. İlk 2–3 epoğun süresinden bitiş tahmini ver: E1 ve E2 en çok 25, E3 ve E4 50'şer, budanmışlar 10'ar
epok; modellerin epok süreleri farklıdır, her model başlayınca tahmini yenile. M4'te süre daha önce ölçülmedi, uydurma.

**Durum:** `tail -5 runs/m4_v2.log` ve `ls runs/v2/experiments/*/result.json` (biten modeller).
**Kesilirse:** 4. adımı yeniden çalıştır; bitenler yüklenir, yarım kalan model baştan başlar. Mac kapatılmasın, oturumdan
çıkılmasın.

## 5. Bitince kontrol ve paket

1. Günlükte `bundle:` ve `recommended variant:` satırları var, `Traceback` yok. "No field photos found" normal.
2. Altı `result.json`: `effnet_lite0`, `mobilenetv3`, `paper_cnn`, `paper_cnn_random`, `effnet_lite0_p30`, `effnet_lite0_p50`.
3. `runs/v2/bundle/models/` içinde 10 ONNX dosyası (FP32 ve INT8).
4. Paketle (depo kökünde). `experiments` da gerekli: saha ince ayarı bu ağırlıklardan başlayacak.

```bash
cp runs/m4_v2.log runs/v2/ && ditto -c -k --keepParent runs/v2 ~/Desktop/tez_v2_sonuc.zip
```

Yaman'a kısa rapor ver: her model için en iyi epok, süre, meyve / kalite / ikisi birden doğruluğu (%95 aralığıyla,
`runs/v2/report/tables/experiments.md`), FP32–INT8 farkı (`compression.md`), *mixed* testi (`mixed_challenge.md`).
Gecikme sayıları M4'e aittir, Raspberry Pi hızı diye yazma. Beklenmedik bir düşüş varsa gizleme, söyle.

Yaman `tez_v2_sonuc.zip` dosyasını kendi Mac'ine götürür, orada `fruitqc/runs/` içine açar ve "v2 geldi" yazar.
