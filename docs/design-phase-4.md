# RidgeRevive — tasarım dönüşümü, 4. aşama

21 Aralık 2026. Önceki aşamaların yerel değişiklikleri korunarak devam edildi.
README'deki sahiplik sınırı, ortak tema, tipografi ve derinlik belirteçleri uygulandı.
Algoritma paketleri ve entegrasyon sözleşmeleri değiştirilmedi.

## Yapılan düzenlemeler

- Görüntü alanına asimetrik, yumuşak omuzlu organik dış çerçeve eklendi.
  Paralel ışık çizgileri, katmanlı kenarlar ve temas gölgesi ortak buz beyazı
  malzemeyi kullanır. Çerçeve çizimi boyut/DPR bazında önbelleklenir.
- Organik şekil kaynak görüntüye maske veya kırpma uygulamaz. Kaynak dikdörtgen
  alanda, özgün en/boy oranıyla gösterilir. İlk yüklemede ve Sığdır seçildiğinde
  görüntünün tamamı görünür alana sığar. Elle yakınlaştırma önceki gibi büyütür;
  görüntü sınırları içindeki kaydırma korunur.
- Araç çubuğu merkezlenmiş yüzen bir malzeme yüzeyine taşındı. Kendi satırı
  ayrıldığı için görüntüyü örtmez. Dar görünümde Sığdır/Karşılaştır ikonları
  kullanılır; erişilebilir adlar ve araç ipuçları korunur.
- Boş durumda çubuk görünür; yakınlaştırma eylemleri ve karşılaştırma kapalıdır.
  Görüntü yüklendiğinde yakınlaştırma eylemleri açılır. Gerçek restorasyon sonucu
  yokken **“Restorasyon sonucu bekleniyor”** açıkça görünür.
- Karşılaştırma yalnız güncel kaynağa ait gerçek bir `RestorationResult`
  bağlandığında kullanılabilir. İki yarı aynı hedef/kaynak dikdörtgenlerini,
  yakınlaştırmayı ve kaydırmayı paylaşır. Sol taraf özgün, sağ taraf restorasyon
  çıktısıdır. Piksel koordinatı ve gri değeri her zaman özgün kaynaktan okunur.
- Başarılı yeni yükleme sonucu ve karşılaştırmayı temizler. Başarısız yükleme
  eski görüntüyü, sonucu ve yakınlaştırma modunu korur. Mevcut üst başlık hata
  satırı yerleşimi gerektiğinde kullanılabilir alanı yeniden boyutlandırabilir;
  koordinat hesabı güncel alana göre aynı yöntemle yapılır.

## Korunan davranışlar

`view_rect → image_rect → source_point` dönüşümü değiştirilmedi. 1:1 fiziksel
ekran pikseli/DPR esaslıdır. Fareye bağlı yakınlaştırma, sürükleme, eksen bazlı
kaydırma sınırları, +/-/0/1 ve yön tuşları, odak görünümü ve Escape korunmuştur.
Kaynak ve temkinli başlangıç maskesi salt okunur kalır.

Tek arka plan yükleme işi, GUI iş parçacığına kuyruklu teslim, dosya sürükleme,
Ctrl+O, 20 MiB dosya sınırı, 8192 px kenar sınırı, 16 milyon piksel sınırı ve
başlık/decode boyut kontrolü aynıdır. Görüntü açmak restorasyon çalıştırmaz.

## Gerçek sonuç bağlama

Gelecekteki işlem işçisi `IntegrationResult.restoration` nesnesini ve kendi
özgün istek nesnesini şu girişe verir:

```python
viewport.set_restoration_result(integration_result.restoration, request=request)
```

`result.request is request`, güncel kaynak pikselleri ve salt okunur ortak
hariç tutma sözleşmesi doğrulanır. Geçersiz bağlama mevcut sonucu değiştirmez.
Bir dizi veya kullanılabilirlik bayrağı karşılaştırmayı açamaz.
`set_restoration_result(None)` sonucu temizler. Arayüz sonuç üretmez, doğrulanmış
maske uydurmaz ve karşılaştırmadan kalite/eşleştirme puanı çıkarmaz.

## Bu aşamada değişen dosyalar

| Dosya | Düzenleme |
| --- | --- |
| `src/app/widgets/viewport_frame.py` | Önbellekli organik dış malzeme |
| `src/app/widgets/viewport.py` | Çerçeve yerleşimi, yüzen çubuk, sonuç bağlantısı ve ortak dönüşümlü karşılaştırma |
| `src/app/theme.py` | Çerçeve, çubuk ve bildirim alanı boyut belirteçleri |
| `src/app/text.py` | Araç ve sonuç bekleyen/hazır/karşılaştırma metinleri |
| `src/app/widgets/icons.py` | Özgün karşılaştırma vektör ikonu |
| `tests/test_app_viewport.py` | Sekiz Qt davranış ve piksel testi |
| `scripts/capture_viewport.py` | Gerçek pencere yakalama ve sentetik PNG yükleme |
| `src/app/README.md` | Yeni davranış, sonuç bağlama ve yakalama açıklamaları |
| `docs/design-phase-4.md` | Bu teslim raporu |

Çalışma ağacındaki diğer değişiklikler önceki aşamalardan kalmıştır.

## Doğrulama

- Tüm testler: **522 başarılı**.
- Yeni görüntü alanı testleri %150 ölçekte ayrıca: **8 başarılı**.
- Portre ve geniş kaynaklarda oran ve dört köşe; gerçek düğme tıklamaları;
  1:1, sığdırma, kaydırma ve ters koordinat dönüşümü; karşılaştırmanın iki
  yarısındaki gerçek piksel değerleri ve özgün piksel okuması doğrulandı.
- Sonuç tipi/istek kimliği/yabancı kaynak reddi, yükleme hatasında önceki durumun
  korunması, yeni kaynakta sonuç temizlenmesi ve odak görünümü test edildi.
- Ek işlevsel kontrol: gerçek `AdaptiveRestorer.restore()` çıktısı bağlandı;
  karşılaştırma etkinleşti. Bu kontrol yalnız sentetik veriyle yapıldı.
- `pip check`: bozuk bağımlılık yok. `git diff --check`: hata yok.

## Gerçek Qt ekran görüntüleri

Windows Qt platformunda `QScreen.grabWindow` kullanıldı; ekran ölçeği %125.
Görüntüler düzenlenmedi. Yüklü örnek 720 × 480 px sentetik gri ton kalibrasyon
görüntüsüdür; mevcut asenkron dosya yükleyicisiyle açıldı. Dört köşe işareti ve
tüm kenarlar görünürdür. Örnekte restorasyon sonucu yoktur; bekleyen durum ve
kapalı karşılaştırma düğmesi gerçek uygulama durumunu gösterir.

| `outputs/phase4/` dosyası | Fiziksel boyut | Durum |
| --- | --- | --- |
| `viewport-empty.png` | 1800 × 940 | Boş |
| `viewport-loaded.png` | 1800 × 940 | Kaynak yüklü, sığdırılmış |
| `viewport-loaded-focus.png` | 1800 × 940 | Yüklü, odak görünümü |
| `viewport-loaded-compact.png` | 1125 × 700 | Yüklü, 900 × 560 mantıksal pencere |

Çıktılar ve sentetik kaynak Git tarafından yok sayılan yerel geliştirme
dosyalarıdır. Masaüstü pencere boyu mevcut ekranın kullanılabilir alanına uyar.
Proje kökünden tekrarlama komutu:

```powershell
python -B scripts/capture_viewport.py
```

## Bekleyen işler

Önceki oturumdaki referans görseli ve ayrı ortak çalışma çerçevesi belgesi depoda
bulunmuyor. Mevcut README ve tema esas alındı; referansla birebir görsel
karşılaştırma, görsel erişilebilir olduğunda yapılabilir.

Restorasyonun arayüzden yürütülmesi ve işçi çıktısının yeni görüntü bağlama
girişine teslim edilmesi sonraki entegrasyon işidir. Bu nedenle uygulama normal
açılışında karşılaştırma gerçek sonuç bekler. Maske düzenleme, bilimsel ölçüm
bağlantıları, eşleştirme ve kalıcı tercihler önceki bekleyen işler olarak sürer.
