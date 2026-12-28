# Uygulama Planı: Pekin PM2.5 Tahmini

Durum: **1-9 tamam**, teslim bekliyor.
Şartlar ve tasarım kararları: [PROJE.md](PROJE.md)

Her aşama, "Bitti sayılır" satırı sağlanınca tamamlanır.

## 1. Kurulum
- [x] Sanal ortam, CUDA destekli PyTorch, pandas, scikit-learn, matplotlib, Optuna
- [x] `requirements.txt`, `.gitignore`
- [x] Sabit rastgelelik tohumu (kodla birlikte)
- **Bitti sayılır:** PyTorch RTX 2060'ı görüyor.

## 2. Veriyi okuma ve tanıma
- [x] 12 istasyon dosyasını indirip birleştirme, tekrar ve saat boşluğu kontrolü
- [x] Görseller: eksik veri haritası, PM2.5 dağılımı, zaman grafiği, saatlik/aylık desen, istasyon kıyası, korelasyon matrisi
- **Bitti sayılır:** 420.768 satır doğrulandı, görseller kaydedildi.

## 3. Ön işleme ve özellik mühendisliği
- [x] Eksik girdileri yalnızca geçmiş değerlerle doldurma; hedefi eksik pencereleri atma
- [x] Saat için sin/cos, rüzgâr için x/y bileşeni, komşu istasyonlar, istasyon bilgisi
- [x] Ölçekleme: ortalama ve sapma sadece eğitim verisinden
- [x] Görseller: doldurma öncesi/sonrası, ölçekleme öncesi/sonrası
- **Bitti sayılır:** Veri sızıntısı testi geçiyor.

## 4. Eğitim / doğrulama / test ayrımı ve pencereler
- [x] Tarihe göre ayırma, karıştırma yok
- [x] Kayan pencere: geçmiş saatler girdi, sonraki 24 saat hedef
- [x] Görseller: ayrım zaman çizelgesi, pencere şeması
- **Bitti sayılır:** Pencere ve ayrım testleri geçiyor.

## 5. Dört model (her biri ayrı dosyada)
- [x] 1D-CNN
- [x] BiLSTM
- [x] CNN-BiLSTM
- [x] CNN-BiLSTM-Attention (bizim hibrit)
- [x] Her model için mimari şeması ve parametre sayısı
- **Bitti sayılır:** Dört model de küçük bir veri parçasını ezberleyebiliyor (boru hattı kontrolü).

## 6. İlk eğitim
- [x] Ortak eğitim döngüsü, early stopping, en iyi ağırlığı kaydetme
- [x] Pencere boyutu deneyi: 24, 48, 72, 168 saat (yalnızca doğrulama verisiyle)
- [x] Dört modelin varsayılan ayarlarla eğitimi ve loss eğrileri
- **Bitti sayılır:** Pencere seçildi ve grafiği hazır.

## 7. Optuna
- [x] Hibrit için 30, diğer üç model için 20'şer deneme
- [x] Aranacaklar: katman boyutu, filtre sayısı, dropout, öğrenme oranı, batch, weight decay
- [x] Görseller: deneme geçmişi, parametre önemi
- **Bitti sayılır:** Her modelin en iyi ayarları JSON dosyasında.

## 8. Yeniden eğitim ve karşılaştırma
- [x] En iyi ayarlarla yeniden eğitim, 3 farklı tohumla ortalama ± sapma
- [x] Test verisinde ölçüm: bütün seçimler bittikten sonra
- [x] Optuna öncesi/sonrası tablo ve loss eğrileri, underfit/overfit yorumu
- [x] Görseller: gerçek-tahmin, 1-24 saat hata eğrisi, karışıklık matrisi, attention ısı haritası
- **Bitti sayılır:** Rapordaki her sayı bir sonuç dosyasına dayanıyor.

## 9. Literatür ve rapor
- [x] En az 5 makaleyi tam metinden okuyup yöntem, veri ve sonuç tablosu
- [x] 12-15 sayfa Word raporu: problem, literatür, veri, adımlar, modeller, sonuçlar, kısıtlar, kaynakça
- **Bitti sayılır:** Sayfa sayısı ve görsellerin okunurluğu kontrol edildi.

## 10. Teslim
- [x] README ile GitHub reposu
- [ ] Reponun **public** olduğunu gizli sekmede kontrol
- [ ] PROJE.md'deki şart listesini tek tek işaretleme
- **Bitti sayılır:** Repo bağlantısı ve rapor teslime hazır.
