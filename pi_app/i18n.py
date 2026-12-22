"""Texts of the dashboard in English and Turkish.

Only what the user *sees* is translated. Everything stored (session_log.csv, folder names, the bundle) stays in English, so
switching the language never changes the data. `name()` translates the fixed vocabularies (fruits, qualities, actions,
capture conditions); `text()` the sentences, with str.format placeholders.
"""

from guided import OTHER

LANGUAGES = {"en": "English", "tr": "Türkçe"}
DEFAULT = "en"

NAMES = {
    "en": {},
    "tr": {
        "apple": "elma", "banana": "muz", "lime": "lime", "orange": "portakal", "pomegranate": "nar",
        "good": "iyi", "mixed": "karışık", "bad": "kötü",
        "ACCEPT": "KABUL", "INSPECT": "İNCELE", "REJECT": "RED", "UNCERTAIN": "EMİN DEĞİL", "UNFAMILIAR": "TANIMADI",
        OTHER: "diğer (bu beşinden değil)",
        "daylight": "gün ışığı", "lamp": "lamba", "daylight + lamp": "gün ışığı + lamba", "dim": "loş",
        "table": "masa", "white paper": "beyaz kâğıt", "black": "siyah", "cloth": "kumaş", "other": "diğer",
        "Guided capture": "Rehberli çekim", "Live camera": "Canlı kamera", "Upload images": "Fotoğraf yükle",
        "Browser snapshot": "Tarayıcı kamerası",
    },
}

TEXTS = {
    "en": {
        "tagline": "Multi-task fruit sorting with explainable AI on the edge",
        "language": "Language / Dil",
        "input": "Input",
        "input_help": "Guided capture: preview → capture → result → continue / redo / correct. "
                      "Live camera: grades every frame continuously.",
        "model_settings": "Model & heatmaps",
        "bundle": "Model bundle",
        "bundle_help": "Folder or fruitqc_bundle.zip from the training notebook",
        "bundle_error": "Can't load the model bundle: {error}",
        "model": "Model",
        "model_help": "★ recommended (fastest variant within 1 point of the full model). "
                      "Size of the ONNX file · test accuracy with fruit and quality both right.",
        "heatmap_method": "Heatmap method",
        "heatmap_opacity": "Heatmap opacity",
        "uncertain_below": "Uncertain below",
        "uncertain_help": "Joint confidence p(fruit) × p(quality). The default was calibrated on the validation set.",
        "flag_unfamiliar": "Flag unfamiliar images",
        "flag_unfamiliar_help": "Says UNFAMILIAR instead of naming a fruit when the picture doesn't look like anything the model "
                                "was trained on (empty table, wall, chart). The limit was set so that about 1 % of real fruit "
                                "photos get flagged.",
        "flag_unfamiliar_off": "This bundle has no unfamiliar.json (run fit_unfamiliar.py), so the check is off.",
        "title": "Fruit type & quality grading",
        "camera_source": "Camera source",
        "camera_source_help": "auto (Pi Camera, else webcam) · picamera · picamera:noir (NoIR colour tuning) · webcam · webcam:1 · "
                              "folder:/path/to/images",
        "smoothing": "Smoothing",
        "smoothing_help": "Averages predictions over frames so the label doesn't flicker. 0 = off.",
        "swap_rb": "Swap red/blue",
        "swap_rb_help": "Tick if colours look wrong (e.g. oranges look blue).",
        "conditions": "Capture conditions",
        "conditions_help": "Written into the log with every photo. Photos of one session are kept together when the model is "
                           "fine-tuned, so start a new session name when you change place, light or day. Keep the date first.",
        "session": "Session",
        "session_help": "e.g. 2026-11-20 kitchen",
        "light": "Light",
        "background": "Background",
        "camera_colour": "Colour, exposure & focus",
        "wb_auto": "White balance: automatic",
        "wb_fixed": "White balance: fixed (red ×{r:.2f}, blue ×{b:.2f})",
        "calibrate_white": "⚪ Calibrate white",
        "calibrate_white_help": "Hold a sheet of white paper so it fills the centre square, in the light you will use, then press, "
                                "once or twice until the numbers stop changing. The colours are then fixed for this light; "
                                "calibrate again when the light changes.",
        "wb_auto_button": "Automatic",
        "wb_auto_button_help": "Go back to the camera's automatic white balance.",
        "exposure": "Exposure compensation",
        "exposure_help": "Negative = darker. On a black background the camera brightens the picture and the fruit looks washed "
                         "out; try −0.5 to −1.",
        "calibrated_toast": "White calibrated: red ×{r:.2f}, blue ×{b:.2f}",
        "calib_error": "Calibration failed: {error}",
        "restart_needed": "This needs the new camera worker: restart the dashboard (sudo systemctl restart fruitqc).",
        "camera_warning": "Camera: {warning}",
        "camera_not_running": "the camera is not running (press Start or Restart camera first)",
        "restart_camera": "↻ Restart camera",
        "restart_camera_help": "Use after changing the camera source or if the picture froze.",
        "log_line": "Log ({name}/session_log.csv): {captures} photos · ✅ {accepted} confirmed · ✏️ {corrected} corrected · "
                    "🔁 {retaken} retaken",
        "log_exact": " · {exact:.0%} of {labelled} labelled photos fully right",
        "step1": "1 · Place the fruit, then press Capture",
        "starting_camera": "Starting the camera…",
        "preview_caption": "Live preview — this centre square is what the model will see",
        "capture": "📸 Capture",
        "no_frame": "No camera frame yet — wait a second and try again.",
        "tips": "**Tips**\n- One fruit, or one batch for *mixed*, centred in the square\n"
                "- Plain background, even light\n- 25–30 cm from the lens (the camera has fixed focus)",
        "tips_2": "**Tips**\n- One fruit, centred in the square\n- Plain background, even light\n- 25–30 cm from the lens",
        "step2": "2 · Result",
        "is_right": "Is this result right?",
        "btn_continue": "✅ Continue",
        "btn_continue_help": "The result is right: the photo is saved with the predicted label.",
        "btn_redo": "🔁 Redo",
        "btn_redo_help": "Retake the photo. This one is kept but not labelled.",
        "btn_wrong": "✏️ Wrong",
        "btn_wrong_help": "Enter the true fruit and quality.",
        "after_unfamiliar": "The model doesn't recognise this picture. No fruit in the square? Press Redo. There is one? Press "
                            "Wrong and label it — these photos are exactly what the next training run needs.",
        "after_uncertain": "The model isn't sure. Redo with the fruit centred and well lit, or enter the true label.",
        "after_ok": "Continue saves this photo with the predicted label (it counts as a correct result in the log).",
        "step3": "3 · What is it really?",
        "model_said": "The model said: {fruit} · {quality}",
        "true_fruit": "True fruit",
        "true_quality": "True quality",
        "true_quality_help": "good = fresh · bad = rotten or damaged · mixed = a batch with both",
        "true_quality_help_2": "good = fresh · bad = rotten or damaged",
        "save_label": "Save label and continue",
        "back": "← Back to the result",
        "photos_log": "Photos & log",
        "per_class": "Labelled photos per fruit × quality (aim for ~30 each):",
        "per_session": "Labelled photos per session: ",
        "orphans": "{n} photo(s) in all/ never got a Continue / Redo / Wrong (tab closed) — they count nowhere.",
        "download_log": "Download the log (CSV)",
        "start": "▶ Start",
        "stop": "■ Stop",
        "other_tab": "Another browser tab is using the camera — only live grading in this tab stops.",
        "press_start": "Press **Start** to begin live grading.",
        "stopped": " · stopped",
        "collect": "Collect field images",
        "collect_help": "Save the current frame with its true label. It goes into the same log and folders as the guided "
                        "capture screen (`benchmark.py --field captures` measures real-world accuracy on them).",
        "save_frame": "Save current frame",
        "saved_toast": "Saved {id} as {fruit} / {quality}",
        "saved_toast_wrong": " (model said {fruit} / {quality})",
        "upload": "Fruit photos",
        "browser_caption": "Uses this browser's camera — works on the Pi's own screen (localhost) or over HTTPS.",
        "take_photo": "Take a photo",
        "about": "About this model",
        "about_intro": "Shared lightweight backbone with two heads (fruit · quality). The heatmaps show which pixels drove each "
                       "decision (warm = strong evidence), computed in closed form from the model's features — no gradients "
                       "needed.",
        "about_model": "**{title}** · {precision} · {params:.2f} M parameters · {macs:.3f} G MACs · {size:.1f} MB",
        "about_test": "Leak-free test set{device}: fruit macro-F1 **{fruit_f1:.3f}**, quality macro-F1 **{quality_f1:.3f}**, "
                      "both right **{exact:.1%}**, bad-fruit recall **{bad_recall:.1%}**, good↔bad swaps **{swap:.2%}**.",
        "about_device": " (measured on {device})",
        "about_actions": "**Actions:** ACCEPT = good · INSPECT = mixed batch (good and bad together) · REJECT = bad · "
                         "UNCERTAIN = confidence below the threshold · UNFAMILIAR = the picture doesn't look like any fruit "
                         "the model knows.",
        "about_actions_2": "**Actions:** ACCEPT = good · REJECT = bad · UNCERTAIN = confidence below the threshold · UNFAMILIAR = the picture doesn't look like any fruit the model knows.",
        "what_model_sees": "What the model sees (centre crop)",
        "fruit_evidence": "Fruit evidence → {x}",
        "quality_evidence": "Quality evidence → {x}",
        "fruit": "Fruit",
        "quality": "Quality",
        "help_uncertain": "Low confidence — show one fruit (or one batch) clearly, centred, well lit.",
        "help_uncertain_2": "Low confidence — show one fruit clearly, centred, well lit.",
        "help_unfamiliar": "Doesn't look like one of the fruits the model knows. If there is a fruit, label it — that is the "
                           "data the model needs.",
        "help_good": "Good: fresh fruit, no visible defects.",
        "help_mixed": "Mixed: a batch with both good and bad fruit.",
        "help_bad": "Bad: rotten, bruised or damaged fruit.",
        "meta": "model {infer:.0f} ms · heatmaps {explain:.0f} ms",
        "meta_unfamiliar": " · unfamiliarity {score:.2f} (limit {limit:.2f})",
    },
    "tr": {
        "tagline": "Uç cihazda açıklanabilir yapay zekâ ile çok görevli meyve ayıklama",
        "language": "Dil / Language",
        "input": "Giriş",
        "input_help": "Rehberli çekim: önizleme → çek → sonuç → doğru / tekrar / düzelt. "
                      "Canlı kamera: her kareyi sürekli sınıflandırır.",
        "model_settings": "Model ve ısı haritaları",
        "bundle": "Model paketi",
        "bundle_help": "Eğitim defterinden gelen klasör ya da fruitqc_bundle.zip",
        "bundle_error": "Model paketi yüklenemedi: {error}",
        "model": "Model",
        "model_help": "★ önerilen (tam modelin 1 puan yakınındaki en hızlı sürüm). ONNX dosya boyutu · meyve ve kalitenin "
                      "ikisinin de doğru olduğu test doğruluğu.",
        "heatmap_method": "Isı haritası yöntemi",
        "heatmap_opacity": "Isı haritası yoğunluğu",
        "uncertain_below": "Bu güvenin altı: emin değil",
        "uncertain_help": "Ortak güven p(meyve) × p(kalite). Varsayılan değer doğrulama kümesinde kalibre edildi.",
        "flag_unfamiliar": "Tanınmayan görüntüleri işaretle",
        "flag_unfamiliar_help": "Görüntü modelin eğitildiği hiçbir şeye benzemiyorsa (boş masa, duvar, grafik) meyve adı yerine "
                                "TANIMADI der. Sınır, gerçek meyve fotoğraflarının yaklaşık %1'i işaretlenecek şekilde seçildi.",
        "flag_unfamiliar_off": "Bu pakette unfamiliar.json yok (fit_unfamiliar.py çalıştırın); kontrol kapalı.",
        "title": "Meyve türü ve kalite sınıflandırma",
        "camera_source": "Kamera kaynağı",
        "camera_source_help": "auto (Pi Kamera, yoksa webcam) · picamera · picamera:noir (NoIR renk ayarı) · webcam · webcam:1 · "
                              "folder:/fotoğraf/klasörü",
        "smoothing": "Yumuşatma",
        "smoothing_help": "Etiket titremesin diye tahminleri kareler arasında ortalar. 0 = kapalı.",
        "swap_rb": "Kırmızı/mavi değiştir",
        "swap_rb_help": "Renkler yanlışsa (ör. portakal mavi görünüyorsa) işaretleyin.",
        "conditions": "Çekim koşulları",
        "conditions_help": "Her fotoğrafla birlikte kayda yazılır. Model ince ayar yapılırken aynı oturumun fotoğrafları bir arada "
                           "tutulur; yer, ışık ya da gün değişince yeni bir oturum adı verin. Tarih başta kalsın.",
        "session": "Oturum",
        "session_help": "ör. 2026-11-20 mutfak",
        "light": "Işık",
        "background": "Arka plan",
        "camera_colour": "Renk, pozlama ve odak",
        "wb_auto": "Beyaz dengesi: otomatik",
        "wb_fixed": "Beyaz dengesi: sabit (kırmızı ×{r:.2f}, mavi ×{b:.2f})",
        "calibrate_white": "⚪ Beyazı kalibre et",
        "calibrate_white_help": "Kullanacağın ışıkta beyaz bir kâğıdı orta kareyi dolduracak şekilde tut ve sayılar değişmeyi bırakana kadar "
                                "bir iki kez bas. Renkler bu ışık için sabitlenir; ışık değişince yeniden kalibre et.",
        "wb_auto_button": "Otomatik",
        "wb_auto_button_help": "Kameranın otomatik beyaz dengesine dön.",
        "exposure": "Pozlama düzeltmesi",
        "exposure_help": "Eksi = daha karanlık. Siyah zeminde kamera görüntüyü aydınlatır ve meyve soluk görünür; −0,5 ile −1 "
                         "arasını dene.",
        "calibrated_toast": "Beyaz kalibre edildi: kırmızı ×{r:.2f}, mavi ×{b:.2f}",
        "calib_error": "Kalibrasyon olmadı: {error}",
        "restart_needed": "Bunun için yeni kamera işçisi gerekiyor: panoyu yeniden başlat (sudo systemctl restart fruitqc).",
        "camera_warning": "Kamera: {warning}",
        "camera_not_running": "kamera çalışmıyor (önce Başlat ya da Yeniden başlat)",
        "restart_camera": "↻ Yeniden başlat",
        "restart_camera_help": "Kamera kaynağını değiştirdikten sonra ya da görüntü dondu ise kullanın.",
        "log_line": "Kayıt ({name}/session_log.csv): {captures} fotoğraf · ✅ {accepted} onaylandı · ✏️ {corrected} düzeltildi · "
                    "🔁 {retaken} tekrar",
        "log_exact": " · etiketli {labelled} fotoğrafın {exact:.0%}'i tamamen doğru",
        "step1": "1 · Meyveyi yerleştir, Çek'e bas",
        "starting_camera": "Kamera başlatılıyor…",
        "preview_caption": "Canlı önizleme — modelin göreceği orta kare budur",
        "capture": "📸 Çek",
        "no_frame": "Henüz kamera görüntüsü yok — bir saniye bekleyip tekrar deneyin.",
        "tips": "**İpuçları**\n- Tek meyve, *karışık* için birkaç meyve birlikte, karenin ortasında\n"
                "- Sade arka plan, düzgün ışık\n- Lensten 25–30 cm (kameranın odağı sabit)",
        "tips_2": "**İpuçları**\n- Tek meyve, karenin ortasında\n- Sade arka plan, düzgün ışık\n- Lensten 25–30 cm",
        "step2": "2 · Sonuç",
        "is_right": "Sonuç doğru mu?",
        "btn_continue": "✅ Doğru",
        "btn_continue_help": "Sonuç doğru: fotoğraf tahmin edilen etiketle kaydedilir.",
        "btn_redo": "🔁 Tekrar",
        "btn_redo_help": "Fotoğrafı yeniden çek. Bu kare saklanır ama etiketlenmez.",
        "btn_wrong": "✏️ Yanlış",
        "btn_wrong_help": "Gerçek meyve ve kaliteyi gir.",
        "after_unfamiliar": "Model bu görüntüyü tanımadı. Karede meyve yok mu? Tekrar'a basın. Var mı? Yanlış'a basıp etiketleyin — "
                            "bir sonraki eğitimin tam ihtiyacı olan fotoğraflar bunlar.",
        "after_uncertain": "Model emin değil. Meyveyi ortalayıp iyi aydınlatarak tekrar çekin ya da gerçek etiketi girin.",
        "after_ok": "Doğru, fotoğrafı tahmin edilen etiketle kaydeder (kayıtta doğru sonuç sayılır).",
        "step3": "3 · Aslında ne?",
        "model_said": "Model dedi ki: {fruit} · {quality}",
        "true_fruit": "Gerçek meyve",
        "true_quality": "Gerçek kalite",
        "true_quality_help": "iyi = taze · kötü = çürük ya da hasarlı · karışık = ikisinin bir arada olduğu grup",
        "true_quality_help_2": "iyi = taze · kötü = çürük ya da hasarlı",
        "save_label": "Etiketi kaydet ve devam et",
        "back": "← Sonuca dön",
        "photos_log": "Fotoğraflar ve kayıt",
        "per_class": "Meyve × kalite başına etiketli fotoğraf (hedef ~30):",
        "per_session": "Oturum başına etiketli fotoğraf: ",
        "orphans": "all/ içindeki {n} fotoğraf hiç Doğru / Tekrar / Yanlış almadı (sekme kapandı) — hiçbir yerde sayılmaz.",
        "download_log": "Kaydı indir (CSV)",
        "start": "▶ Başlat",
        "stop": "■ Durdur",
        "other_tab": "Kamerayı başka bir tarayıcı sekmesi de kullanıyor — sadece bu sekmedeki canlı sınıflandırma durur.",
        "press_start": "Canlı sınıflandırma için **Başlat**'a basın.",
        "stopped": " · durdu",
        "collect": "Saha fotoğrafı topla",
        "collect_help": "Anlık kareyi gerçek etiketiyle kaydet. Rehberli çekimle aynı kayda ve klasörlere gider "
                        "(`benchmark.py --field captures` gerçek dünya doğruluğunu bunlarla ölçer).",
        "save_frame": "Bu kareyi kaydet",
        "saved_toast": "{id} kaydedildi: {fruit} / {quality}",
        "saved_toast_wrong": " (model {fruit} / {quality} demişti)",
        "upload": "Meyve fotoğrafları",
        "browser_caption": "Bu tarayıcının kamerasını kullanır — Pi'nin kendi ekranında (localhost) ya da HTTPS üzerinden çalışır.",
        "take_photo": "Fotoğraf çek",
        "about": "Bu model hakkında",
        "about_intro": "İki başlı (meyve · kalite) ortak hafif omurga. Isı haritaları her kararı hangi piksellerin belirlediğini "
                       "gösterir (sıcak renk = güçlü kanıt); modelin özniteliklerinden kapalı formda hesaplanır, gradyan gerekmez.",
        "about_model": "**{title}** · {precision} · {params:.2f} M parametre · {macs:.3f} G MAC · {size:.1f} MB",
        "about_test": "Sızıntısız test kümesi{device}: meyve makro-F1 **{fruit_f1:.3f}**, kalite makro-F1 **{quality_f1:.3f}**, "
                      "ikisi de doğru **{exact:.1%}**, kötü meyve yakalama **{bad_recall:.1%}**, iyi↔kötü karışması **{swap:.2%}**.",
        "about_device": " ({device} üzerinde ölçüldü)",
        "about_actions": "**Kararlar:** KABUL = iyi · İNCELE = karışık grup (iyi ve kötü birlikte) · RED = kötü · "
                         "EMİN DEĞİL = güven eşiğin altında · TANIMADI = görüntü modelin bildiği hiçbir meyveye benzemiyor.",
        "about_actions_2": "**Kararlar:** KABUL = iyi · RED = kötü · EMİN DEĞİL = güven eşiğin altında · TANIMADI = görüntü modelin bildiği meyvelere benzemiyor.",
        "what_model_sees": "Modelin gördüğü (orta kare)",
        "fruit_evidence": "Meyve kanıtı → {x}",
        "quality_evidence": "Kalite kanıtı → {x}",
        "fruit": "Meyve",
        "quality": "Kalite",
        "help_uncertain": "Düşük güven — tek bir meyveyi (ya da bir grubu) ortalanmış ve iyi aydınlatılmış gösterin.",
        "help_uncertain_2": "Güven düşük: tek meyveyi net, ortada ve iyi ışıkta gösterin.",
        "help_unfamiliar": "Modelin bildiği meyvelerden birine benzemiyor. Meyve varsa etiketleyin — modelin ihtiyacı olan veri bu.",
        "help_good": "İyi: taze, görünür kusuru olmayan meyve.",
        "help_mixed": "Karışık: iyi ve kötü meyvenin bir arada olduğu grup.",
        "help_bad": "Kötü: çürük, ezik ya da hasarlı meyve.",
        "meta": "model {infer:.0f} ms · ısı haritaları {explain:.0f} ms",
        "meta_unfamiliar": " · tanınmazlık {score:.2f} (sınır {limit:.2f})",
    },
}


# ---------------------------------------------------------------- project switch and paper mode (ACCEE 2027)
NAMES["en"].update({
    "thesis": "Graduation project", "paper": "Paper (ACCEE 2027)",
    "L1": "window daylight", "L2": "white light", "L3": "warm ceiling fluorescent", "B1": "plain white", "B2": "cluttered",
    "pear": "pear",
})
NAMES["tr"].update({
    "thesis": "Bitirme projesi", "paper": "Bildiri (ACCEE 2027)",
    "L1": "pencere gün ışığı", "L2": "beyaz ışık", "L3": "sıcak (sarı) tavan floresanı", "B1": "düz beyaz", "B2": "karışık",
    "pear": "armut",
})
TEXTS["en"].update({
    "project": "Project",
    "project_help": "Graduation project: the FruitQC model, guided capture with labels. Paper: the field set of the ACCEE "
                    "2027 paper (fruit ID, 3 lights × 2 backgrounds × 4 angles, no prediction shown). The two keep separate "
                    "folders and logs.",
    "paper_tagline": "Field set for the paper: every fruit, every condition, every angle",
    "paper_conditions_help": "Set once per sitting. L1 window daylight · L2 white light · L3 warm ceiling fluorescent; "
                             "B1 plain white · B2 cluttered.",
    "paper_capturer": "Taken by",
    "paper_title": "Paper field set (ACCEE 2027)",
    "paper_intro": "Type the fruit's ID, then take its four angles in each of the six light × background conditions "
                   "(24 photos). No prediction is shown on purpose: quality is labelled later, per fruit, by two "
                   "annotators who must not be influenced by the model.",
    "paper_fruit_id": "Fruit ID",
    "paper_fruit_id_help": "AP apple · BN banana · OR orange · PR pear · PG pomegranate (pear and pomegranate are never used for training), then a number: "
                           "AP01, BN12. The tag stays out of the camera's view.",
    "paper_bad_id": "“{id}” is not a fruit ID. Use AP, BN, OR or PR followed by a number, e.g. AP01.",
    "paper_need_id": "Type a fruit ID to start.",
    "paper_angle": "Angle",
    "paper_angle_help": "Turn the fruit a quarter turn between angles. Pick an angle that is already done to retake it: "
                        "the kit keeps the latest photo of each angle.",
    "paper_capture": "📸 Capture angle {k}/{n}",
    "paper_retake": "🔁 Retake angle {k}",
    "paper_saved": "Saved {path}",
    "paper_condition_done": "All four angles done in this condition. Change the light or background, or type the next fruit.",
    "paper_tips": "- One fruit, centred in the square, 25–30 cm from the lens\n- Same distance for every fruit\n"
                  "- Press ⚪ Calibrate white only once, at the start (white paper, L1); do not recalibrate when the light changes: the colour difference is part of the condition",
    "paper_progress": "Paper set: progress per fruit",
    "paper_empty": "No paper photos yet.",
    "paper_folder": "Folder: {folder} (images/<ID>/…, capture_log.csv — fruitpi_kit's pi_index.py reads it as is)",
    "focus": "Focus",
    "sharpness_now": "Sharpness of the centre square now: {s:.0f} (higher = sharper; compare only with the same fruit and light)",
    "focus_fixed_help": "This camera has fixed focus. Put a fruit in the centre at the working distance and turn the lens "
                        "slowly with the lens tool until the sharpness number is highest; then don't move the camera.",
    "focus_auto": "Autofocus (it may hunt between shots).",
    "focus_manual": "Fixed focus at {d:.2f} dioptres (≈ {cm:.0f} cm).",
    "focus_sweep": "🎯 Set focus on the fruit",
    "focus_sweep_help": "Put a typical fruit in the centre square at the fixed distance, then press: the lens is moved through "
                        "its range, the sharpest position is kept and saved. Every later photo uses it (no autofocus hunting).",
    "focus_sweeping": "Moving the lens and measuring sharpness…",
    "focus_done": "Focus fixed at {d:.2f} dioptres",
    "focus_auto_button": "Back to autofocus",
    "paper_span_warning": "{id}: photos span {first} – {last}. One fruit gets one quality label, so take all 24 shots on "
                          "the same day; otherwise note it for the labellers or retake the fruit.",
})
TEXTS["tr"].update({
    "project": "Proje",
    "project_help": "Bitirme projesi: FruitQC modeli, etiketli rehberli çekim. Bildiri: ACCEE 2027 bildirisinin saha seti "
                    "(meyve kimliği, 3 ışık × 2 arka plan × 4 açı, tahmin gösterilmez). İkisinin klasörleri ve kayıtları ayrıdır.",
    "paper_tagline": "Bildiri saha seti: her meyve, her koşul, her açı",
    "paper_conditions_help": "Her oturumda bir kez ayarla. L1 pencere gün ışığı · L2 beyaz ışık · L3 sıcak (sarı) tavan floresanı; "
                             "B1 düz beyaz · B2 karışık.",
    "paper_capturer": "Çeken",
    "paper_title": "Bildiri saha seti (ACCEE 2027)",
    "paper_intro": "Meyvenin kimliğini yaz, sonra altı ışık × arka plan koşulunun her birinde dört açıdan çek (24 fotoğraf). "
                   "Tahmin bilerek gösterilmez: kalite sonra, meyve başına, modelden etkilenmemesi gereken iki "
                   "etiketleyici tarafından belirlenir.",
    "paper_fruit_id": "Meyve kimliği",
    "paper_fruit_id_help": "AP elma · BN muz · OR portakal · PR armut · PG nar (armut ve nar eğitimde hiç kullanılmaz), ardından numara: "
                           "AP01, BN12. Etiket kameranın görüş alanına girmesin.",
    "paper_bad_id": "“{id}” bir meyve kimliği değil. AP, BN, OR ya da PR ve ardından numara yaz, ör. AP01.",
    "paper_need_id": "Başlamak için bir meyve kimliği yaz.",
    "paper_angle": "Açı",
    "paper_angle_help": "Açılar arasında meyveyi çeyrek tur çevir. Yeniden çekmek için tamamlanmış bir açıyı seç: "
                        "kit her açının en son fotoğrafını kullanır.",
    "paper_capture": "📸 Açı {k}/{n} çek",
    "paper_retake": "🔁 Açı {k} yeniden çek",
    "paper_saved": "Kaydedildi: {path}",
    "paper_condition_done": "Bu koşulda dört açı da tamam. Işığı ya da arka planı değiştir veya sıradaki meyveyi yaz.",
    "paper_tips": "- Tek meyve, karenin ortasında, mercekten 25–30 cm\n- Her meyvede aynı uzaklık\n"
                  "- ⚪ Beyazı kalibre et'e yalnızca başta bir kez bas (beyaz kâğıt, L1); ışık değişince yeniden basma: renk farkı koşulun parçası",
    "paper_progress": "Bildiri seti: meyve başına ilerleme",
    "paper_empty": "Henüz bildiri fotoğrafı yok.",
    "paper_folder": "Klasör: {folder} (images/<ID>/…, capture_log.csv — fruitpi_kit'in pi_index.py'si doğrudan okur)",
    "focus": "Odak",
    "sharpness_now": "Orta karenin şu anki netliği: {s:.0f} (yüksek = daha net; yalnızca aynı meyve ve ışıkta karşılaştır)",
    "focus_fixed_help": "Bu kameranın odağı sabit. Çalışma uzaklığında karenin ortasına bir meyve koy ve lens anahtarıyla "
                        "merceği yavaşça çevirerek netlik sayısını en yükseğe getir; sonra kameraya dokunma.",
    "focus_auto": "Otomatik odak (çekimler arasında kayabilir).",
    "focus_manual": "Sabit odak: {d:.2f} diyoptri (≈ {cm:.0f} cm).",
    "focus_sweep": "🎯 Odağı meyveye ayarla",
    "focus_sweep_help": "Sabit uzaklıkta karenin ortasına tipik bir meyve koy ve bas: mercek tüm aralıkta gezdirilir, en net "
                        "konum bulunup kaydedilir. Sonraki bütün çekimler bu konumu kullanır (otomatik odak kayması olmaz).",
    "focus_sweeping": "Mercek hareket ettiriliyor, netlik ölçülüyor…",
    "focus_done": "Odak {d:.2f} diyoptride sabitlendi",
    "focus_auto_button": "Otomatik odağa dön",
    "paper_span_warning": "{id}: fotoğraflar {first} – {last} arasına yayılmış. Her meyveye tek kalite etiketi verildiği "
                          "için 24 çekimin hepsi aynı gün yapılmalı; değilse durumu etiketleyicilere not et ya da meyveyi "
                          "yeniden çek.",
})


def name(lang, key):
    """Display name of a fruit / quality / action / condition; the English key itself when there is no translation."""
    return NAMES.get(lang, {}).get(key, key)


def text(lang, key, **kw):
    s = TEXTS.get(lang, {}).get(key) or TEXTS["en"][key]
    return s.format(**kw) if kw else s
