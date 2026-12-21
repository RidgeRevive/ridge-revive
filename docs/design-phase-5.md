# RidgeRevive — tasarım dönüşümü, 5. aşama

21 Aralık 2026. Önceki aşamaların yerel değişiklikleri korunarak devam edildi.
README'deki sahiplik sınırı, ortak renk/tipografi/malzeme ve derinlik belirteçleri
uygulandı. Bilimsel algoritmalar, entegrasyon sözleşmeleri ve kaynak pikselleri değiştirilmedi.

## Yapılan düzenlemeler

- Alt konsol tek yükseltilmiş yüzeyde toplandı: ortak buz beyazı geçiş, temas
  gölgesi, iç ışık kenarı, hasar örnekleri, şiddet, doğrulama maskesi ve işlem düğmesi.
- Altı hasar türü elle çizilen sentetik çizgi dokularıyla gösterilir: temiz,
  bulanık, gürültülü, çizikli, kısmen eksik ve düşük kontrastlı örnekler.
  Doku çizimi kaynak görüntüye erişmez; örnekler analiz veya tahmin değildir.
- Doku düğmesi ve açılır liste çift yönlü eşleşir. Seçimler gerçek `DamageType`
  üyeleridir. Qt'nin `StrEnum` değerlerini metne dönüştürmesi, türü geri veren
  `EnumSelectionCombo` erişimiyle ele alındı; sözleşmeye metin geçirilmez.
- Temiz görüntüde yalnız `Severity.NONE` vardır ve şiddet kontrolü kilitlidir.
  Hasarlı türlerde MILD/MODERATE/SEVERE kullanılabilir. Hasarlı türler arasında
  geçerli şiddet korunur; temiz seçilince NONE'a dönülür.
- Klavyede Tab, oklar, Enter ve Boşluk ile doku seçilebilir. Seçim ve odak
  çerçeveleri ortak mavi tasarım dilini kullanır.
- Masaüstünde altı örnek tek satırdadır. Dar görünümde üç sütun/iki satıra
  geçilir; şiddet, maske ve işlem düğmesi kontrollü satırlara ayrılır.
  Sayfanın minimum boyut kuralı, konsol büyüdüğünde görüntü araç çubuğunun
  görüntünün içine sıkışmasını önler. 900 × 560 boyutta dikey kaydırma ile erişim korunur.

## Gerçek bağlantı ve hazırlık koşulları

İçe aktarılabilir API, bağlı işlem anlamına gelmez. Konsol gerçek eylemler için
şu bağlantı girişini sunar:

```python
controls.bind_actions(mask_editor=open_mask_editor, restoration=submit_request)
controls.set_prepared_request(request)
```

Maske düğmesi için güncel kaynak, gerçek çağrılabilir düzenleyici ve boşta durum
gerekir. Restorasyon düğmesi ayrıca güncel kaynak pikselleri ve seçili
DamageType/Severity ile eşleşen gerçek `RestorationRequest`, en az bir doğrulanmış
piksel ve bağlı yürütme işlevi gerektirir. Tıklama aynı istek nesnesini bağlı
işleve iletir; konsol istek veya doğrulanmış maske üretmez.

Scratch/partial_missing için eksik konumlandırmanın bütün görüntüyü hariç tutması
gibi ortak sözleşme kuralları aynıdır. Tamamen hariç tutulan maskeyle düğme açılmaz.
Maske alanı gerçek doğrulanmış piksel sayısını veya henüz doğrulanmış alan olmadığını gösterir.

Kaynak veya elle seçim değişince hazırlık temizlenir. Yükleme sırasında kontroller
kapanır. Başarısız yükleme önceki kaynak/hazırlığı korur; başarılı yeni yükleme
temizler. Zoom/pan kaynak kimliğini değiştirmediği için hazırlığı bozmaz.
Gelecekteki işlem işçisi `set_busy(...)` ile kendi işlem durumunu bildirebilir.

Sınıflandırma API durumu ayrı gösterilir. Normal uygulamada model bağlı değildir;
“Model bağlı değil · Otomatik tahmin kullanılamıyor” metni bunu açıkça belirtir.
Model/checkpoint yüklenmez, tahmin yapılmaz. Başlangıçta düzenleyici ve restorasyon
işçisi de bağlı değildir; düğmelerin kapalı kalması mevcut gerçek durumu yansıtır.

## Bu aşamada değişen dosyalar

| Dosya | Düzenleme |
| --- | --- |
| `src/app/widgets/restoration_console.py` | Bütünleşik konsol, enum erişimi, hazırlık ve gerçek eylem bağlantıları |
| `src/app/widgets/damage_samples.py` | Sentetik doku çizimleri ve klavye erişimli seçim düğmeleri |
| `src/app/pages/command_center.py` | Konsol bileşeni, kaynak/busy senkronizasyonu ve minimum yerleşim kuralı |
| `src/app/theme.py` | Ortak doku düğmesi boyut/radyus belirteçleri |
| `src/app/text.py` | Hazırlık, eksik bağlantı ve model durumu metinleri |
| `tests/test_app_console.py` | Dokuz Qt davranış testi |
| `scripts/capture_console.py` | Yerel Qt konsol ekran yakalama |
| `src/app/README.md` | Güncel konsol davranışı ve bağlantı girişleri |
| `docs/design-phase-5.md` | Bu teslim raporu |

`RestorationControls`, önceki `pages.command_center` içe aktarma yolundan da
erişilebilir. Diğer yerel değişiklikler önceki aşamalardan kalmıştır.

## Doğrulama

- Tüm testler: **531 başarılı**.
- Yeni konsol testleri %150 ölçekte ayrıca: **9 başarılı**.
- Gerçek Qt tıklaması/klavye seçimi, enum nesne kimlikleri, şiddet kuralları,
  kaynak/bağlantı/istek koşulları ve bağlı işleve aynı isteğin teslimi doğrulandı.
- Hatalı/eski istek reddi, seçim değişiminde temizleme, tamamen hariç tutulan
  maskede engelleme, busy ve başarısız/yeni yükleme durumları test edildi.
- Dar pencerede satırlara ayrılma, yatay taşma olmaması ve dikey kaydırmayla
  kontrollere erişim doğrulandı. Önceki menü ve görüntü alanı testleri de geçti.
- `pip check`: bozuk bağımlılık yok. `git diff --check`: hata yok.

## Gerçek Qt ekran görüntüleri

Windows Qt platformunda `QScreen.grabWindow` ile, %125 ekran ölçeğinde alındı;
görseller düzenlenmedi. Kaynak, mevcut asenkron yükleyiciyle açılan 240 × 160 px
sentetik çizgi görüntüsüdür. İşlem sonucu, tahmin veya bağlı işçi taklit edilmedi.
Konsolun tamamını göstermek için çalışma alanı aşağı kaydırıldı.

| `outputs/phase5/` dosyası | Fiziksel boyut | Durum |
| --- | --- | --- |
| `console-desktop.png` | 1800 × 940 | Gürültü / Orta, kaynak yüklü, bağlantılar bekleniyor |
| `console-clean.png` | 1800 × 940 | Temiz / NONE, şiddet kilitli |
| `console-compact.png` | 1125 × 875 | 900 × 700 mantıksal pencere, üç sütunlu örnekler |

Çıktılar ve sentetik kaynak Git tarafından yok sayılan yerel geliştirme dosyalarıdır.
900 × 560 minimum boyut ayrıca testlerle doğrulandı. Proje kökünde tekrar yakalama:

```powershell
python -B scripts/capture_console.py
```

## Bekleyen işler

Gerçek maske düzenleyicisinin, asenkron restorasyon işçisinin ve eğitilmiş
sınıflandırma modelinin uygulamaya bağlanması sonraki entegrasyon işidir. Konsolun
bağlantı ve hazırlık girişleri hazırdır; bu aşama işlem yürütmeyi kendiliğinden açmaz.

Önceki oturumdaki referans görseli ve ayrı ortak çalışma çerçevesi belgesi depoda
bulunmuyor. Mevcut README ve ortak tema esas alındı; referansla birebir görsel
karşılaştırma, görsel erişilebilir olduğunda yapılabilir.
