# v2 eğitimi: Colab adımları

Kapsam: elma, muz, portakal, nar × iyi / kötü (13.992 görüntü). Lime ve *mixed* eğitimde yok; *mixed* yalnızca zorlama
testinde kullanılır. "İyi elma" klasöründeki 15 muz görüntüsünü defter kendisi düzeltir. v1 sonuçlarına dokunulmaz.

Süre: v1'de dört ana model yaklaşık 50'şer dakika, iki budanmış model 21'er dakika sürmüştü, toplam yaklaşık 4 saat. Bu kez
veri %18 daha az.

## 1. Defteri Drive'a yükle

`training/train_fruitqc.ipynb` dosyasını Drive'da **`BATU/archive/fruitqc/training/`** klasörüne yükle. Drive sorarsa
"ikisini de sakla" de: oradaki eski defterde Ekim eğitiminin çıktıları var. Veri zip'i (`fruitqc/data/fruitnet_clean.zip`)
zaten Drive'da, yeniden yükleme.

## 2. Aç ve GPU seç

1. Yeni yüklediğin deftere sağ tıkla → Birlikte aç → **Google Colaboratory**.
2. Çalışma zamanı → Çalışma zamanı türünü değiştir → **T4 GPU**.
3. Doğru defter mi? 2. bölümün ilk satırında `"v2"` yazmalı.

## 3. Başlat

Çalışma zamanı → **Tümünü çalıştır**. Drive iznini sen onayla.

İlk birkaç dakikada "3. Data" bölümünde şunlar görünmeli:

| | train | val | test |
|---|---:|---:|---:|
| apple / good | 786 | 168 | 180 |
| banana / good | 798 | 138 | 192 |

Sayılar farklıysa veya kırmızı bir hata çıkarsa durdur, ekran görüntüsünü gönder.

## 4. Eğitim sürerken

- Sekme açık, Mac uyanık kalsın.
- Bağlantı koparsa yeniden **Tümünü çalıştır**: biten modeller Drive'dan yüklenir, yarım kalan model baştan başlar.
- Bitince `fruitqc_bundle.zip` kendiliğinden iner. Aynı dosya Drive'da `fruitqc/runs/v2/` klasöründe de durur.
- Son bölüm "No field photos found" derse sorun değil; saha ince ayarını bozuk meyveler çekildikten sonra yapacağız.
- Tablolardaki **INT8 doğrulukları Colab'da yanlış çıkar** (işlemci farkı). Asıl sayılar Mac'te ölçülür.

## 5. Bittikten sonra

`fruitqc_bundle.zip` dosyasını Mac'te `fruitqc/runs/v2/` klasörüne koy ve "v2 geldi" yaz.
