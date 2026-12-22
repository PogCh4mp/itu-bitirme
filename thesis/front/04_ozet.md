# Özet

`[TODO: bölüm Türkçe özet istemiyorsa bu sayfa çıkarılır.]`

Küçük paketleme tesislerinde meyveler hâlâ gözle, türüne ve kalitesine göre ayrılmaktadır. Bu tezde düşük maliyetli ve
eksiksiz bir seçenek geliştirilmiştir: kameralı bir Raspberry Pi 5, meyvenin adını söyler, kalitesini belirler ve iki
kararın da dayanağını gösterir. Ortak bir EfficientNet-Lite0 gövdesi ile iki doğrusal çıkış katmanından oluşan tek bir
evrişimli ağ, FruitNet veri setindeki beş meyveyi ve üç kalite sınıfını ayırt eder. Birbirinin kopyasına yakın
fotoğraflar (yalnızca önceden çoğaltılmış kopyalar veri setinin %28'idir) bölmeden önce gruplanmış, böylece test kümesine
sızıntı önlenmiştir; alışılmış rastgele bölmenin doğruluğu yalnızca yaklaşık yarım puan şişirdiği gösterilmiştir. Eğitim
sonrası INT8 nicemlemeyle ağ 3,8 MB'a inmekte, Raspberry Pi 5 üzerinde görüntü başına 6,9 ms'de çalışmakta ve test
görüntülerinin %99,4'ünde meyveyi ve kaliteyi birlikte doğru bilmektedir (%95 güven aralığı 98,3–99,9). Aynı kümede
FruitQ-GradeX temel modelinin yeniden gerçeklenmiş hâli %95,2'ye ulaşmaktadır. Nicemleme 0,08 puana mal olup 2,9 kat hız
kazandırırken kanalların %30 ve %50'sinin yapısal olarak budanması 3,4 ve 10,6 puan kaybettirmiştir. Nicemlenmiş modelin
x86 işlemcide ölçülen doğruluğu 35 puana varan ölçüde yanlış çıkmıştır; bu nedenle ölçüm hedef cihazda yapılmalıdır. Çıkış
katmanları havuzlanmış öznitelikler üzerinde doğrusal olduğundan, iki kararın Grad-CAM ve Grad-CAM++ ısı haritaları geri
yayılım olmadan, kapalı formda ve nicemlenmiş model üzerinde hesaplanmaktadır. Enerji puanı, bilinen bir meyve içermeyen
görüntüleri reddetmek için kullanılmıştır. Sistem, sonraki ince ayar için her çekimi kaydeden bir Streamlit panosu olarak
çalışmaktadır. Cihazın kendi kamerasıyla 26 meyveden çekilen 592 fotoğrafta aynı model iki etiketi birlikte yalnızca
%56,6 oranında doğru bilmiş (42,2–70,4), güven ve enerji denetimleri de hataları ayırt edememiştir: veri setindeki
doğruluk, kullanımdaki doğruluğu öngörmemiştir. `[SAHA SONUCU BEKLENİYOR: ince ayardan sonra ayrılmış meyvelerdeki
doğruluk; sayılar güncellenecek.]`

**Anahtar kelimeler:** meyve kalite sınıflandırma; çok görevli öğrenme; uç yapay zekâ; eğitim sonrası nicemleme; yapısal
budama; sınıf etkinleştirme haritası; Grad-CAM; dağılım dışı örnek tespiti; Raspberry Pi.
