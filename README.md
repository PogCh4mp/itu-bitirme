# fruitpi_kit — FruitQ-GradeX'ten Raspberry Pi 5'e

Bu kit, "Does Benchmark Accuracy Survive the Field? Multi-Task Fruit Quality Grading on Raspberry Pi 5" bildirisinin (ACCEE 2027) bütün deneylerini çalıştırmak için hazırlandı:

- **A:** FruitQ-GradeX modelinin dürüst test protokolüyle yeniden değerlendirilmesi
- **B:** Pi kamerayla test seti çekimi
- **C:** Alan farkı ve ince ayar
- **D:** Grad-CAM ve maske içi enerji oranı
- **E:** Pi 5 üzerinde gecikme, bellek ve enerji ölçümleri

Plan ve görev kartları ayrı dokümanda: "Kayra & Yaman · 2 Aylık Bildiri Planı".

> **Üç değişmez kural**
> 1. `test.csv` yalnız en sonda, **bir kez** kullanılır. Model seçimi ve ayar `val.csv` ile yapılır.
> 2. Aynı fiziksel meyve (ya da yakın kopya görüntüler) hiçbir zaman hem eğitimde hem testte olmaz; bölmeler `group_id` ile yapılır.
> 3. Bildiride DOI'si açılıp okunmamış hiçbir kaynağa atıf yapılmaz.

## Klasör yapısı

```
fruitpi_kit/
  src/                    eğitim ve analiz (bilgisayar / Colab / Kaggle)
    common.py             sınıf sıraları, görüntü yükleme (Pi de kullanır)
    fruitnet_index.py     FruitNet klasörü -> indeks CSV
    dedup_phash.py        yakın kopyaları bulur, group_id verir
    make_splits.py        gruplu %70/%15/%15 bölme
    model.py              FruitQ-GradeX yeniden uygulaması + MobileNetV3-Small + EfficientNetB3
    data.py, schedules.py veri hattı, artırma, döngüsel öğrenme oranı
    train.py              eğitim (ve Pi verisiyle ince ayar)
    evaluate.py           doğruluk, F1, bootstrap güven aralığı, armut raporu, koşul kırılımı
    gradcam.py            Grad-CAM görselleri ve maske içi enerji oranı
    export_tflite.py      Pi için FP32 ve INT8 TFLite
    make_label_sheets.py  Pi çekimlerinden etiketleme sayfaları
    kappa.py              iki etiketleyici arasında Cohen kappa
    pi_index.py           Pi seti indeksi + ince ayar bölmesi
  pi/                     Raspberry Pi üzerinde çalışanlar
    capture.py            kamera çekim aracı
    benchmark.py          gecikme, bellek, sıcaklık, enerji, kamera hattı ölçümü
  tools/
    make_tables.py        sonuç dosyalarından bildiri tablolarının değerlerini üretir
  tests/
    make_fake_fruitnet.py sahte veri üretici
    smoke_test.sh         bütün zinciri sahte veriyle sınar (~1 dk)
```

## Kurulum

### Eğitim tarafı (Colab, Kaggle ya da laboratuvar bilgisayarı)

```bash
pip install -r requirements-train.txt     # Colab'da çoğu hazır; en azından: pip install imagehash
bash tests/smoke_test.sh                  # "TAMAM" görmelisiniz
```

Colab'da FruitNet'i Google Drive'a koyun ve Drive'ı bağlayın (`from google.colab import drive; drive.mount('/content/drive')`).
Bütün komutlar kitin kök klasöründen çalıştırılır.

### Raspberry Pi 5

```bash
sudo apt update && sudo apt full-upgrade -y
rpicam-hello -t 5000                      # kamera görüntüsü gelmeli
python3 -m venv --system-site-packages ~/fruitpi-venv   # picamera2'yi görebilmek için
source ~/fruitpi-venv/bin/activate
pip install -r requirements-pi.txt        # ai-edge-litert kurulmazsa: pip install tflite-runtime
```

Pi'de TensorFlow kurmanıza gerek yok. Pi yalnız `pi/` betiklerini, `src/common.py` dosyasını ve dışa aktarılmış `.tflite` modellerini kullanır.

## Adım adım

Aşağıda `/veri/FruitNet` FruitNet'in açıldığı klasördür; kendi yolunuzu yazın.

### 1. FruitNet indeksi — Kayra

FruitNet: https://data.mendeley.com/datasets/b6fftwbr2v/1

```bash
python src/fruitnet_index.py --root /veri/FruitNet --out data/fruitnet_index.csv
```

Çıktıdaki 4 meyve × iyi/kötü sayıları aşağıdaki gibi olmalı. 8 Aralık kararıyla guava yerine nar kullanılıyor
(saha setinde guava yok); elma, muz ve portakal FruitQ-GradeX Tablo I ile aynı, guavalı satır yalnızca karşılaştırma için:

| Meyve | İyi | Kötü |
| --- | --- | --- |
| Apple | 1149 | 1141 |
| Banana | 1113 | 1087 |
| Orange | 1216 | 1159 |
| Pomegranate | 5940 | 1187 |
| *(Guava, kullanılmıyor)* | *1152* | *1129* |

Toplam 13.992 görüntü olmalı (FruitQ-GradeX'in guavalı seti 9.146). Nar iyi sınıfı tek başına %42'si: dengeli örnekleme
ya da sınıf ağırlığı gerekir; ayrıca bütün gri tonlu ve çok büyük FruitNet görüntüleri Pomegranate_Good'da. Fark varsa nedenini README'nin sonundaki "Notlar" bölümüne yazın.

### 2. Kopya denetimi — Kayra

```bash
python src/dedup_phash.py --index data/fruitnet_index.csv --root /veri/FruitNet \
    --out data/fruitnet_index_dedup.csv --pairs-out data/dup_pairs.csv --threshold 6
```

`dup_pairs.csv` dosyasındaki en benzer 10 çifti açıp gözle bakın. Gerçekten aynı meyve mi? Eşik çok gevşekse ilgisiz görüntüler aynı kümeye düşer; bunu "en büyük küme" satırından anlarsınız. Kaç kopya bulunduğu bildiride raporlanacak.

### 3. Bölme — Kayra

```bash
python src/make_splits.py --index data/fruitnet_index_dedup.csv --out-dir data/splits/fruitnet
```

`data/splits/fruitnet/` klasörünü depoya koyun; herkes aynı bölmeyi kullanacak.

### 4. Eğitim — Kayra

```bash
# FruitQ-GradeX yeniden uygulaması (makale ayarları: 50 epok, batch 32, CLR 1e-5..1e-3)
python src/train.py --split-dir data/splits/fruitnet --root /veri/FruitNet --backbone fruitq --out runs/fruitq
# Karşılaştırma omurgaları (ImageNet ağırlıkları internetten iner)
python src/train.py --split-dir data/splits/fruitnet --root /veri/FruitNet --backbone mobilenetv3s --out runs/mnv3s
python src/train.py --split-dir data/splits/fruitnet --root /veri/FruitNet --backbone efficientnetb3 --batch 16 --out runs/effb3
```

Her `runs/...` klasöründe `best.keras` (en düşük doğrulama kaybı), `history.csv` ve `config.json` oluşur.

### 5. Test değerlendirmesi — Kayra (her model için yalnız bir kez)

```bash
python src/evaluate.py --model runs/fruitq/best.keras --csv data/splits/fruitnet/test.csv \
    --root /veri/FruitNet --out-dir results/fruitq_fruitnet_test
```

`metrics.json` dosyası doğruluk, makro F1 ve %95 güven aralığını içerir. Karışıklık matrisleri CSV olarak yazılır. Bu sonuç, eski makaledeki %97,7 ve %99,2 ile karşılaştırılacak (RQ1).

### 6. Pi çekimleri — Yaman

Kodlar:

| Kod | Anlamı |
| --- | --- |
| L1 | Pencere ışığı |
| L2 | Laboratuvar floresanı |
| L3 | Loş sıcak LED |
| B1 | Düz beyaz arka plan |
| B2 | Karışık arka plan |
| AP / BN / OR / PR | Elma / muz / portakal / armut (ör. AP01) |

Her oturumda tek bir koşul sabit tutulur ve bütün meyveler o koşulda çekilir. 6 koşulun her biri için:

```bash
python pi/capture.py --lighting L1 --background B1 --capturer yaman
python pi/capture.py --lighting L1 --background B2 --capturer yaman
# ... L2/L3 için de aynı
```

Görüntüler `data/pi_raw/images/<ID>/`, kayıt `data/pi_raw/capture_log.csv` dosyasına gider. Meyve başına koşul başına 4 açı çekilir.

### 7. Etiketleme ve kappa — Kayra ve Yaman

```bash
python src/make_label_sheets.py --capture-log data/pi_raw/capture_log.csv --root data/pi_raw --out-dir data/labels
```

`data/labels/sheets/` klasöründeki sayfalara bakarak `labels_template.csv` dosyasını HER BİRİNİZ AYRI doldurun: `labels_kayra.csv` ve `labels_yaman.csv`. Birbirinizin etiketine bakmayın.

```bash
python src/kappa.py --a data/labels/labels_kayra.csv --b data/labels/labels_yaman.csv --out-dir data/labels
```

Anlaşmazlıkları Özgün Hoca, `disagreements.csv` dosyasındaki `final` sütununa yazarak çözer.

### 8. Pi seti indeksi ve alan farkı (RQ2, armut)

```bash
python src/pi_index.py --capture-log data/pi_raw/capture_log.csv --agreed data/labels/agreed.csv \
    --adjudicated data/labels/disagreements.csv --out data/pi_index.csv --ft-dir data/splits/pi_ft
python src/evaluate.py --model runs/fruitq/best.keras --csv data/pi_index.csv --root data/pi_raw \
    --group-col fruit_id --out-dir results/fruitq_pi
```

Armut eğitimde hiç yok. Sonuçlarda ayrıca raporlanır: modelin armudu hangi meyve sandığı, ne kadar emin olduğu ve kaliteyi doğru bilip bilmediği. `by_condition.csv` dosyası ışık ve arka plan kırılımını verir.

### 9. İnce ayar (C deneyi)

```bash
python src/train.py --split-dir data/splits/pi_ft --root data/pi_raw --init-model runs/fruitq/best.keras \
    --epochs 15 --step-size 200 --out runs/fruitq_pi_ft
python src/evaluate.py --model runs/fruitq_pi_ft/best.keras --csv data/splits/pi_ft/test.csv \
    --root data/pi_raw --group-col fruit_id --out-dir results/fruitq_pi_ft
```

Karşılaştırmayı adil yapmak için ince ayarsız model de `data/splits/pi_ft/test.csv` üzerinde değerlendirilmeli.

### 10. TFLite ve Pi ölçümleri — Yaman

Bilgisayarda:

```bash
python src/export_tflite.py --model runs/fruitq/best.keras --rep-csv data/splits/fruitnet/train.csv \
    --root /veri/FruitNet --out-dir export/fruitq
# Eğitim bitmeden ölçüm hattını denemek için (1. hafta):
python src/export_tflite.py --untrained --backbone fruitq --out-dir export/fruitq_untrained
```

`export/` klasörünü Pi'ye kopyalayın. Pi'de:

```bash
python pi/benchmark.py --model export/fruitq/model_fp32.tflite --runs 500
python pi/benchmark.py --model export/fruitq/model_int8.tflite --runs 500
python pi/benchmark.py --model export/fruitq/model_int8.tflite --sustained 600     # ısıl davranış, 10 dk
python pi/benchmark.py --model export/fruitq/model_int8.tflite --camera 60         # uçtan uca FPS
```

**Enerji ölçümü:**
1. Pi açık, hiçbir program çalışmıyorken güç ölçerdeki ortalama gücü 60 s boyunca okuyun: bu `P_boş` değeridir.
2. Aşağıdaki komutu çalıştırın:

   ```bash
   python pi/benchmark.py --model export/fruitq/model_int8.tflite --power-window 120 --p-idle <P_boş>
   ```

3. 120 saniye boyunca ölçerdeki ortalama gücü okuyun ve sorulduğunda girin.

Betik çıkarım başına enerjiyi hesaplar: (P_aktif − P_boş) × süre / çıkarım sayısı. Aktif soğutucu takılıysa bunu not edin.

### 11. Grad-CAM ve maske içi enerji (RQ3)

```bash
python src/gradcam.py --model runs/fruitq/best.keras --csv data/pi_index.csv --root data/pi_raw \
    --out-dir results/gradcam_pi --n-overlays 24
```

CSV'ye `mask_relpath` sütunu (beyaz = meyve) eklenirse maske içi enerji oranı da hesaplanır. Maske üretimi 5. haftanın işi.

### 12. Bildiri tabloları — Kayra ve Yaman (Ladin istatistikleri kontrol eder)

Bildirideki hiçbir sayı elle yazılmaz. Tablo değerleri `tools/make_tables.py` ile sonuç dosyalarından alınır; `--fmt word` Word tablosuna yazılacak değerleri sekmeyle ayrılmış olarak basar. Her satırın sonunda değerin geldiği dosya yazar; kullanılan sonuç dosyaları depoya işlenir. Yollar örnektir.

```bash
# Tablo 1: FruitNet test seti
python tools/make_tables.py --fmt word bench \
  --row "FruitQ-GradeX (reimpl.);random;0.52 M=results/fq_random/test/metrics.json" \
  --row "FruitQ-GradeX (reimpl.);grouped;0.52 M=results/fq_grouped/test/metrics.json" \
  --row "MobileNetV3-S;grouped;1.24 M=results/mnv3/test/metrics.json" \
  --row "EfficientNet-B3;grouped;11.57 M=results/effb3/test/metrics.json"

# Tablo 2: saha seti (sıfır atış değerlendirmesi de pi_ft/test.csv üzerinde yapılmalı)
python tools/make_tables.py --fmt word field \
  --row "FruitQ-GradeX=results/fq/pi_zs/metrics.json,results/fq/pi_ft/metrics.json" \
  --cond-zs results/fq/pi_zs/by_condition.csv --cond-ft results/fq/pi_ft/by_condition.csv

# Tablo 3: armut sınaması (sıfır atış predictions.csv; AUROC burada hesaplanır)
python tools/make_tables.py --fmt word pear --row "FruitQ-GradeX=results/fq/pi_zs/predictions.csv"

# Tablo 4: Grad-CAM enerji oranı (gradcam.py'ye mask_relpath sütunlu CSV verilmiş olmalı)
python tools/make_tables.py --fmt word xai --records results/gradcam_pi/gradcam_records.csv \
  --index data/pi_masked.csv --root data/pi_raw --label "Field" --by background

# Tablo 5: Raspberry Pi ölçümleri (model;hassasiyet=bench.json;model dosyası;doğruluk farkı)
python tools/make_tables.py --fmt word edge \
  --row "FruitQ-GradeX;FP32=results/bench_fq_fp32.json;export/fruitq/model_fp32.tflite" \
  --row "FruitQ-GradeX;INT8=results/bench_fq_int8.json;export/fruitq/model_int8.tflite;-0.8"
```

Betik şüpheli durumlarda uyarı basar: Pi dışında yapılmış ölçüm, sıfır atış ile ince ayarın farklı görüntülerde değerlendirilmesi, çok az yanlış tahmin gibi.

## Yeniden uygulama varsayımları (Ladin kontrol edecek)

Makalede verilenler birebir uygulandı:

- Tablo II'deki katman boyutları (224 → 112 → 56 → 28 → 14, GAP, Dense 512)
- İki softmax başlık (4 ve 2 sınıf)
- Kayıp ağırlıkları 1,5 / 1,0
- Adam ve üçgen döngüsel öğrenme oranı (1e-5 ile 1e-3 arası, adım 2000)
- 50 epok
- Veri artırma: döndürme ±40°, kaydırma %20, iki yönde çevirme, yakınlaştırma ±%30, kayma 0,2, parlaklık %70–130, kanal kaydırma ±20

Makalede yazmayan, varsayılan ayrıntılar:

1. Evrişimlerde bias kullanılmadı (ardından BatchNorm geldiği için).
2. Tüm evrişimler 3×3, stride 1, `same` dolgu.
3. Görüntüler ortadan kare kesilip 224×224'e bilineer olarak küçültülüyor (FruitNet zaten kare). Ölçekleme modelin içinde yapılıyor.
4. Batch boyutu 32.
5. En iyi model, makaledeki gibi doğrulama setiyle seçiliyor; fark şu ki sonuçlar ayrı tutulmuş test setinde raporlanıyor.

## Sık sorunlar

- **`Could not locate class 'TriangularCLR'`:** Modeli kendi kodunuzla yüklüyorsanız önce `import schedules` yapın ya da `keras.models.load_model(yol, compile=False)` kullanın.
- **Pi'de `ai_edge_litert` kurulmuyor:** `pip install tflite-runtime` deneyin; `benchmark.py` hangisi varsa onu kullanır.
- **Pi'de `picamera2` bulunamıyor:** Sanal ortam `--system-site-packages` ile açılmamıştır.
- **Kamera hattında renkler ters görünüyor:** `benchmark.py --camera` yalnız hız ölçer. Canlı demo yazarken kırmızı bir nesneyle renk sırasını kontrol edin.

## Notlar

(Gözlemlerinizi, farkları ve kararları buraya tarihleriyle yazın.)
