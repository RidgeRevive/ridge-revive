# RidgeRevive — tasarım dönüşümü, 6. aşama

21 Aralık 2026. Önceki yerel değişiklikler korundu. README'deki sahiplik sınırları
ve ortak renk, tipografi, malzeme, derinlik ve erişilebilirlik kuralları uygulandı.
Algoritma paketleri ve ortak bilimsel sözleşmeler değiştirilmedi.

## Yapılan düzenlemeler

Sağ üst Ayrıntı paneli artık özgün, salt okunur görüntüden gerçek piksel yakın
planı gösterir. İlk yüklemede merkezdeki 32 × 32 bölge seçilir. Görüntüye tıklama,
odaktaki görüntüde D tuşu veya panelin görünür alan düğmesi seçimi günceller.
Kenarlar kaynak sınırlarına sıkıştırılır; küçük görüntüler eksiksiz kullanılır.
Kaynak aralığı ve boyutlar panelde görünür.

Ana görüntüdeki mavi/beyaz seçim çerçevesi aynı kaynak bölgesini gösterir.
Seçim mevcut `source_point` dönüşümünü kullanır; işaret mevcut `image_rect`
üzerinden çizilir. Zoom, pan, 1:1, sığdırma ve karşılaştırmada kaynak bölgesi
korunur. Yakın plan en yakın komşuyla, fiziksel pikselin tam sayı katında çizilir;
restorasyon görüntüsü veya ekran görüntüsü yakın plan kaynağı yapılmaz.

Sağ alt Analiz özeti ortak yüzeyde üç değer, doluluk çizgisi ve ayrı durum
açıklaması sunar. Eksik sonuç **—** olarak kalır. Gerçek sıfır kapsam **0%**
olarak gösterilir; bilinmeyen değer yerine sıfır kullanılmaz.

| Gösterge | Gerçek kaynak |
| --- | --- |
| Kalite puanı | `result.quality.after.score`, kalite durumu AVAILABLE ve raporlar puanlanmışsa |
| Güvenilir alan | `100 × result.coverage` |
| Analiz kapsamı | `100 × result.analysis_coverage` |

Bağlama girişi:

```python
command_center.set_integration_result(result, request=request)
```

Bu giriş `IntegrationResult` tipini, özgün istek kimliğini, güncel kaynak
piksellerini, hizalı/salt okunur maskeleri, maskelerle tutarlı kapsamları,
analiz alanının güvenilir alanın altkümesi olmasını ve puan için gerçek analiz
komşuluğu desteğini doğrular. Geçersiz sonuç önceki ekran durumunu değiştirmez.
Karşılaştırma ve göstergeler aynı sonuca bağlanır; panel puan hesaplamaz veya uydurmaz.

Yeni kaynak başarıyla yüklenince yakın plan merkezlenir ve eski sonuç temizlenir.
Yükleme sırasında ve hata durumunda önceki kaynak, yakın plan ve sonuç korunur;
durum açıklaması bunu belirtir. Yalnız restorasyon görüntüsünün değiştirilmesi
eski analiz değerlerini temizler. `set_integration_result(None)` karşılaştırma ve
analizi temizler; özgün yakın planı korur. Bilgi satırlarına ayrılan sabit alan,
metin değişiminden kaynaklanan görüntü kaymasını önler.

## Bu aşamada değişen dosyalar

| Dosya | Düzenleme |
| --- | --- |
| `src/app/analysis_readout.py` | Gerçek sonuç doğrulaması ve gösterge verileri |
| `src/app/widgets/detail_view.py` | Özgün piksel kırpması ve yakın plan çizimi |
| `src/app/widgets/inspector.py` | Ayrıntı ve Analiz özeti yerleşimi/durumları |
| `src/app/widgets/gauge.py` | Değer birimi, Türkçe sayı gösterimi ve durum satırı |
| `src/app/widgets/viewport.py` | Kaynak bölgesi seçimi, işareti ve klavye eylemi |
| `src/app/pages/command_center.py` | Kaynak/sonuç/panel senkronizasyonu |
| `src/app/theme.py` | Ortak yakın plan ve gösterge ölçüleri |
| `src/app/text.py` | Yakın plan, yükleme ve analiz açıklamaları |
| `tests/test_app_inspector.py` | On Qt davranış/gerçek piksel testi |
| `scripts/capture_inspector.py` | Gerçek Qt ve gerçek pipeline çıktısı yakalama |
| `src/app/README.md` | Güncel kullanım ve bağlama açıklamaları |
| `docs/design-phase-6.md` | Bu rapor |

## Doğrulama ve gerçek Qt görüntüleri

- Tüm testler: **541 başarılı**; arayüz testleri **125 başarılı**.
- Yeni 10 test %150 ölçekte ayrıca başarılı. Gerçek piksel kırpmaları, köşeler,
  küçük kaynaklar, koordinatlar, zoom/pan/karşılaştırma, gerçek pipeline değerleri,
  sıfır/bilinmeyen ayrımı, geçersiz sonuç reddi, yeniden yükleme/hata ve dar düzen test edildi.
- `pip check` ve `git diff --check` başarılı.

Windows Qt penceresi %125 ölçekle `QScreen.grabWindow` kullanılarak yakalandı;
görseller düzenlenmedi. Kaynak, asenkron yükleyiciyle açılan 256 × 192 px sentetik
kalibrasyon görüntüsüdür. Sonuçlu yakalamada gerçek `IntegrationPipeline` ve
`AdaptiveRestorer` çalıştırıldı. Yalnız bu test örneği kendi doğrulanmış iç alan
maskesini açıkça sağlar; normal yükleme tüm pikselleri doğrulanmamış saymayı sürdürür.

| `outputs/phase6/` dosyası | Fiziksel boyut | Durum |
| --- | --- | --- |
| `inspector-empty.png` | 1800 × 940 | Boş / değerler bekleniyor |
| `inspector-source.png` | 1800 × 940 | Gerçek piksel yakın planı / analiz bekleniyor |
| `inspector-result.png` | 1800 × 940 | Gerçek sonuç: kalite 78,9; güvenilir alan %85,9; analiz %82,6 |
| `inspector-compact.png` | 1125 × 875 | 900 × 700 mantıksal dar pencere |

Geliştirme çıktıları Git tarafından yok sayılır. Tekrar yakalama:

```powershell
python -B scripts/capture_inspector.py
```

## Bekleyen işler

Gerçek işlem işçisinin çıktısını yeni bağlama girişine teslim etmesi, maske
düzenleyicisi ve eğitilmiş sınıflandırma modelinin uygulamaya bağlanması önceki
entegrasyon işleri olarak sürer. Arayüz görüntü açılmasıyla analiz başlatmaz.

Önceki referans görseli ve ayrı ortak çalışma çerçevesi belgesi depoda bulunmuyor.
Mevcut README ve ortak tema esas alındı; referansla birebir karşılaştırma görsel
erişilebilir olduğunda yapılabilir.
