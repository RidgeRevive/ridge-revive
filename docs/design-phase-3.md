# RidgeRevive — tasarım dönüşümü, 3. aşama

21 Aralık 2026. Önceki oturumun yerel, henüz Git'e eklenmemiş arayüzü
üzerinden devam edildi; mevcut dosyalar silinmedi veya geri alınmadı.
README'deki uygulama sahipliği ve ortak tema kuralları uygulandı.

## Yapılan düzenlemeler

- Parmak izi merkezi, katmanlı yaylar ve altı halka dilimi; kartlarla aynı
  buz beyazı geçişler, ışıklı kenarlar, temas gölgesi ve derinlik belirteçlerini kullanır.
- Seçili bölüm mavi kontur ve noktayla; kullanılamayan bölümler kilitle gösterilir.
  İkonlar ve Türkçe başlıklar döndürülmeden çizilir.
- Çizim, gerçek widget maskesi ve tıklama hesabı aynı `QPainterPath` geometrisini
  paylaşır. Bölüm aralıkları seçim yapmaz; kilitli bölümler sayfa açmaz.
  Kapanış başlar başlamaz bölüm tıklamaları devre dışı kalır.
- Kapalı menü 76 px; açık menü masaüstünde 320, kompakt görünümde 264 px.
  Menü içerik üzerine açılır; içerik alanına ayrılan genişlik değişmez.
- Çalışma alanı, Ayarlar ve Hakkında kayıtları korunmuştur. Restorasyon, Kalite
  ve Eşleştirme aynı kullanılabilirlik durumlarında kalır.
- Tab/Shift+Tab açık menü içinde dolaşır; yön tuşları kilitli bölümleri atlar.
  Enter/Boşluk seçim yapar. Escape önce menüyü, sonraki Escape odak görünümünü kapatır.
  Seçim, Escape ve dışarı tıklama odağı merkeze döndürür; dış tık alttaki kontrolü çalıştırmaz.
  Başka uygulamaya geçiş menüyü kapatır. Programatik dış odak değişimi yeni odağı korur.
- Azaltılmış hareket ve kompakt görünüme geçiş, yarım kalmış açılışı doğru
  son konuma ve odağa tamamlar. Mevcut 200 ms geçiş korunmuştur.

## Bu aşamada değişen dosyalar

| Dosya | Düzenleme |
| --- | --- |
| `src/app/widgets/navigation.py` | Malzeme çizimi, bölüm düğmeleri ve etkileşim düzeltmeleri |
| `src/app/widgets/wheel_geometry.py` | Ortak halka dilimi geometrisi |
| `src/app/theme.py` | Menü boyutları, iç yarıçap, yay genişliği ve bölüm aralığı |
| `tests/test_app_navigation.py` | Yedi gerçek Qt giriş ve davranış testi |
| `scripts/capture_navigation.py` | Yerel Qt penceresinden tekrarlanabilir ekran yakalama |
| `src/app/README.md` | Güncel menü davranışı ve ekran yakalama komutu |
| `docs/design-phase-3.md` | Bu teslim raporu |

Çalışma ağacındaki diğer uygulama dosyaları önceki oturumdan kalmıştır.
Algoritma paketleri ve görüntü verisi değiştirilmemiştir.

## Doğrulama

- Tüm testler: **514 başarılı** (`python -B -m unittest discover -s tests -q`).
- Yeni menü testleri %150 ölçekte ayrıca: **7 başarılı**. Gerçek bölüm tıklaması,
  hit alanları, kilitler, klavye/odak, hızlı yön değiştirme, kapanış anındaki tıklama,
  azaltılmış hareket ve yeniden boyutlandırma doğrulandı.
- Yüklü sentetik görüntünün kaynak nesnesi, ekran konumu ve görüntü dikdörtgeni
  açma/kapatma boyunca aynı kaldı.
- `pip check`: bozuk bağımlılık yok. `git diff --check`: hata yok.

## Gerçek Qt ekran görüntüleri

Dosyalar `outputs/phase3/` içinde, Git tarafından yok sayılan yerel geliştirme
çıktılarıdır. Windows Qt platformunda `QScreen.grabWindow` ile doğrudan alındı;
üretilmiş veya düzenlenmiş görsel kullanılmadı. Ekran ölçeği %125'tir.
Masaüstü pencere boyu mevcut ekranın kullanılabilir alanına göre sınırlandı.

| Dosya | Fiziksel boyut | Mantıksal pencere |
| --- | --- | --- |
| `menu-closed.png` | 1800 × 940 | 1440 × 752, kapalı |
| `menu-open.png` | 1800 × 940 | 1440 × 752, açık |
| `menu-compact-closed.png` | 1125 × 700 | 900 × 560, kapalı |
| `menu-compact-open.png` | 1125 × 700 | 900 × 560, açık |

Tekrarlamak için proje kökünde:

```powershell
python -B scripts/capture_navigation.py
```

## Bekleyen işler

Önceki oturumdaki referans görseli ve ayrı bir ortak çalışma çerçevesi belgesi
bu depoda bulunmadı. Mevcut README, ortak tema belirteçleri ve parmak izi geometrisi
esas alındı. Referansla birebir görsel karşılaştırma, görsel erişilebilir olduğunda yapılabilir.

Önceki aşamalardan kalan bilimsel arayüz bağlantıları, maske düzenleme, analiz,
restorasyon yürütme, eşleştirme ve kalıcı tercihler sonraki çalışmalar olarak sürer.
Bu aşamadaki menü işi tamamlanmıştır.
