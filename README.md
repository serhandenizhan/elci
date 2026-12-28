# Elci

Gerçek zamanlı Türk İşaret Dili (TİD) tanıma ve sıra tabanlı iletişim prototipi (COE401 / SWE403 bitirme projesi, İstinye Üniversitesi). Profesyonel tercümanın yerine geçmez ve ticari kullanımı yoktur. İlk senaryolar hastane ve eczanedir.

## Durum

2026-12-28 itibarıyla:

| Alan | Durum |
|---|---|
| Tarayıcıda landmark çıkarımı, WebSocket akışı, canlı segmentasyon | Çalışıyor |
| İzole işaret tanıma (BiLSTM ve Transformer) | BosphorusSign22k hastane ve eczane alt kümeleriyle eğitildi |
| Senaryo modu, güven eşiği, web arayüzü | Çalışıyor |
| Cümle üretimi (TR/EN), konuşmadan metne, konuşma ekranı, parmak alfabesi, dağıtım | Planlandı, henüz yapılmadı |

Eğitilmiş checkpoint'ler ve gerçek sınıf listeleri bu depoda yer almaz. Yeni klonlanan depo yer tutucu bir modelle çalışır.

## Sonuçlar

Tüm çevrimdışı sayılar, veri seti videolarında işaretçi bağımsız bölmelerle ve test işaretçisi 5 işaretçi arasında döndürülerek ölçülmüştür. Canlı uygulamanın doğruluğunu ölçmezler.

| Ölçüm | Sonuç |
|---|---|
| Hastane, 44 etiket, test Top-1, 5 katın ortalaması (BiLSTM / Transformer) | %92,7 / %92,7 |
| Demo model türü (varyant gruplu Transformer, ayna artırımı), ortalama kelime doğruluğu, hastane / eczane | %91,2 / %88,6 |
| Kameradan ekrana gecikme, MacBook kamerası, 85 klip, BiLSTM, önceki bitiş beklemesi (300 ms) | p50 470 ms, p95 528 ms |
| Kayıtlı videoda gecikme, Mac mini, güncel bitiş beklemesi (500 ms) | p50 557 ms, p95 591 ms |

Canlı tanıma çevrimdışı sayıların belirgin şekilde altındadır ve henüz düzgün biçimde ölçülmemiştir:

- Bir kişinin yaptığı gayriresmi kontrolde (denemeler sayılmadı) denenen işaretlerin çoğu tanındı.
- Başka bir işaretçiyle yapılan sayımlı denemede üç işarette 15 denemenin 4'ü doğruydu ve 7 rastgele hareketin tümüne bir kelime atandı.

Ayrıntılar (İngilizce): [experiments/training](experiments/training/README.md), [experiments/live](experiments/live/README.md), [experiments/latency](experiments/latency/README.md), [experiments/segmentation](experiments/segmentation/README.md).

## Bilinen Sınırlamalar

- Modelde "işaret değil" sınıfı yoktur; güven eşiğini geçen her hareket bilinen bir kelimeye eşlenir.
- Eğitim verisindeki biçimden farklı yapılan işaretler çoğu zaman tanınmaz.
- BosphorusSign22k videoları yatay olarak aynalanmış görünüyor (veriden çıkarım; yazarlar doğrulamadı). İki eli de kapsamak için ayna artırımı kullanılır.
- Mevcut demo model, aynalama sırasında ağız köşesi noktalarını yer değiştiren düzeltmeden önce eğitildi. Etkisi ölçülmedi; yeniden eğitim bekliyor.
- Arasında 0,5 saniye veya daha kısa duraklama olan iki işaret tek klipte birleşebilir.
- Canlı testler şu ana kadar çok az işaretçiyi kapsıyor ve akıcı bir TİD kullanıcısı içermiyor.

## Mimari

Hibrit uç + bulut:
- Tarayıcı, el ve üst gövde poz landmark'larını MediaPipe Tasks API ile çıkarır (ham video cihazdan çıkmaz).
- FastAPI + WebSocket backend işaret tanımayı (PyTorch BiLSTM / Transformer), senaryo filtrelemeyi ve sıcaklık ölçekli skorlar üzerinde güven eşiğini uygular. Cümle üretimi planlanmaktadır.

## Yerelde Çalıştırma

```bash
python -m venv ~/.venvs/elci && source ~/.venvs/elci/bin/activate
pip install -r requirements.txt
uvicorn src.api.app:app --reload --port 8000
```

`http://localhost:8000` adresini açın ve kamera düğmesine basın. Sayfa MediaPipe Tasks'ı (`@mediapipe/tasks-vision@1.3.0`) ve modellerini herkese açık CDN'lerden yükler, landmark'ları tarayıcıda çıkarır ve `ws://localhost:8000/ws/landmarks` adresine yalnızca koordinat gönderir. Kamera erişimi için `localhost` veya HTTPS gerekir.

Bir senaryo seçin (Genel, Hastane, Eczane), kamerayı başlatın, bir işaret yapın, ardından ellerinizi kısa bir süre sabit tutun veya indirin. Sunucu akışı el hareketine göre tek işaretlik kliplere böler ve her klip için bir tahmin döndürür; sayfa tanınan işareti güven değeriyle gösterir veya model emin değilse tekrar etmenizi ister. Varsayılan olarak yer tutucu model ve yer tutucu hastane/eczane işaret listeleri kullanılır, bu yüzden tahminler anlamlı değildir.

Eğitilmiş bir modeli çalıştırmak için PyTorch'u kurun ve `ELCI_MODEL_PATH` değişkenini `src/models/trainer.py` tarafından yazılan bir checkpoint'e (`best.pt`) yönlendirin:

```bash
pip install -r requirements-ml.txt
ELCI_MODEL_PATH=/path/to/best.pt uvicorn src.api.app:app --port 8000
```

Dosya yoksa veya yüklenemiyorsa sunucu hata vererek durur; yer tutucu modele geri dönmez. Checkpoint'leri depo dışında tutun.

Senaryolar, yer tutucu listeler içeren `config/scenarios.json` dosyasındadır. Gerçek sınıf listeleri bu herkese açık depoya eklenmez: depo dışında bir dosyada tutun ve `ELCI_SCENARIOS_PATH` değişkenini o dosyaya yönlendirin. Etiketler modelin eğitildiği Türkçe görünen adlardır; `threshold` ise altında sayfanın tekrar istediği güven değeridir:

```json
{"hospital": {"threshold": 0.6, "labels": ["doktor", "hastane"]}, "pharmacy": {"threshold": 0.6, "labels": ["ilaç"]}}
```

```bash
ELCI_SCENARIOS_PATH=/path/to/scenarios.json uvicorn src.api.app:app --port 8000
```

Dosyayı düzenledikten sonra sunucuyu yeniden başlatın. Eğitilmiş modelde etiketler büyük/küçük harf ayrımı yapılmadan eşleştirilir (Türkçe noktalı ve noktasız i dahil). Yüklü modelin bilmediği etiketler günlüğe uyarı yazılarak atlanır; etiketi kalmayan senaryo gizlenir.

Testler:

```bash
pytest -q
node --test tests/js/*.test.mjs
```

Model testleri PyTorch gerektirir (`pip install -r requirements-ml.txt`); kurulu değilse atlanır.

CI (`.github/workflows/ci.yml`) her pull request'te iki test paketini ve depoda veri, ağırlık veya gizli anahtar izlenmediğini denetleyen kontrolü çalıştırır.

JS testleri, `web/js/landmarks.js` içindeki tarayıcı normalizasyonunun `tests/fixtures/landmark_sample.json` üzerinde Python referansını birebir ürettiğini kontrol eder.

## Eğitim

```bash
pip install -r requirements.txt -r requirements-ml.txt
python -m src.models.run_training --manifest /path/manifest.csv \
    --data-dir /path/landmarks --out-dir /path/runs/exp1 --arch both
```

- Manifest `video_path,label,signer_id,sample_id` sütunlarını içerir; her örnek `<data-dir>/<sample_id>.npz` dosyasından okunur (`src.extraction.batch` çıktısı).
- İki model aynı işaretçi bağımsız bölmeyi ve seed'i kullanır. Bölme `split.json` dosyasına yazılır; `--split-file` ile yeniden kullanılabilir veya `--val-signers` ve `--test-signers` ile elle belirlenebilir.
- Otomatik bölme, örnek sayısı medyanın yarısından az olan işaretçiyi eğitim kümesinde tutar.
- Erken durdurma ve sıcaklık kalibrasyonu doğrulama kümesini kullanır. Test kümesi yalnızca son Top-1, Top-5 ve ECE için kullanılır. Modeli ve kırpma ayarını test sonuçlarına göre değil, doğrulama Top-1 sütununa göre seçin.
- Doğrulama kümesinde hata yoksa sıcaklık hesaplanamaz: 1.0 kalır, tabloda `not fitted` yazar ve güven skoru kalibre edilmiş sayılmamalıdır.
- Karşılaştırma tablosu yalnızca veri, bölme, segmenter, eğitim ve artırım ayarları aynı olan çalıştırmaları içerir.
- `--trim live` her klibi canlı segmenter kuralıyla (`LIVE_CONFIG`) keser. Varsayılan `none` değeridir.
- `--live-augment` eğitimde canlı kameraya benzeyen girdiler de kullanır: dinlenen elin eksik olması, alt gövde ve dirseklerin dar kadrajın dışında kalması, daha az kare. Varsayılan olarak kapalıdır.
- `--mirror-augment` eğitimde kliplerin ayna görüntüsünü de (diğer el) 0,5 olasılıkla kullanır. Varsayılan olarak kapalıdır. El veya yön ile ayrılan işaretler arasında karışmayı artırabilir, bu yüzden kelime çiftlerini kontrol edin.
- Her çalıştırma modeli aynı şekillerde bozulmuş ayrılmış klipler üzerinde de ölçer (`comparison.md` içindeki ikinci tablo). Bozulmalar landmark'lar üzerinde benzetilir; yön gösterirler, kamera sonucu değildirler. Sabit değerler `src/models/distortions.py` dosyasındadır.
- Sonuçlar `comparison.md` dosyasında ve model başına bir klasördedir (`best.pt`, `summary.json`, `run_config.json`, `test_metrics.json`, `predictions.npz`). Çıktı klasörünü depo dışında tutun.

Sunucu `best.pt` dosyasını `TorchSignPredictor.from_checkpoint` ile yükleyebilir.

`notebooks/bosphorus_pilot_training.ipynb` pilot eğitimi ücretsiz bir Colab GPU'sunda çalıştırır.

## Veri Seti

Ozdemir, O., Kindiroglu, A. A., Camgoz, N. C., and Akarun, L. BosphorusSign22k Sign Language Recognition Dataset, 2020. Erişim izni yazarlar tarafından verilir; veri burada yeniden dağıtılmaz.

## Proje Dokümanları (İngilizce)

- [ELCI_PROJECT_CONTEXT.md](ELCI_PROJECT_CONTEXT.md): Kapsam, mimari, veri, landmark sözleşmesi, değerlendirme eşikleri ve ekip rolleri için tek doğruluk kaynağı.
- [claude.md](claude.md): Her adımdan sonra güncellenen proje günlüğü.

## Çalışma Kuralları

- `main` dalına doğrudan push yapılmaz. Özellik/düzeltme dallarında (`feat/...`, `fix/...`, `docs/...`) çalışın ve Pull Request açın.
- Veri seti, çıkarılmış landmark, model ağırlığı veya gizli anahtar asla commit edilmez.
- Kod, dosya adları, commit mesajları ve teknik dokümanlar İngilizce, kod yorumları Türkçedir. Bu README istisnadır ve Türkçedir.
