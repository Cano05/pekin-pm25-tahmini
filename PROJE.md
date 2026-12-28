# Pekin PM2.5 Tahmini: Hibrit CNN-BiLSTM-Attention

## Problem
Son 24 saatin hava kirliliği ve hava durumu verisinden, sonraki 24 saatin saatlik PM2.5 değerini tahmin etmek. Amaç, kirli saatleri önceden bilip insanları uyarabilmek.

Başlangıç değeri 72 saatti; pencere deneyi 24 saati seçti.

## Veri seti
- **Kaynak:** UCI Beijing Multi-Site Air Quality, https://archive.ics.uci.edu/dataset/501/beijing+multi+site+air+quality+data
- **DOI:** 10.24432/C5RK5G, lisans CC BY 4.0
- **Boyut:** 12 istasyon, saatlik, 420.768 satır (indirilip sayıldı)
- **Dönem:** 1 Mart 2013 - 28 Şubat 2017
- **Sütunlar:** PM2.5, PM10, SO2, NO2, CO, O3, sıcaklık, basınç, çiy noktası, yağmur, rüzgâr yönü ve hızı
- **Eksikler:** PM2.5 %2,08; en çok eksik CO %4,92

## Hocanın şartları
- [x] Veri seti kaynağı yazılı, veri küçük değil
- [x] Problem tanımı ve literatürdeki çözümler, en az 5 makale
- [x] Tüm makine öğrenmesi basamakları ve kararların gerekçesi
- [x] Özellik mühendisliği
- [x] Eğitim/test oranının açıklaması
- [x] Zaman serisi ayrımı ve pencere boyutu seçimi, görselle
- [x] En az 4 yöntem, biri bizim hibrit; her algoritma ayrı Python dosyasında
- [x] Attention'ın mimarideki yeri gösterilmiş
- [x] Optuna ile en az 15-20 deneme, yeniden eğitim ve kıyas
- [x] Loss eğrileri, early stopping, underfit/overfit kontrolü
- [x] Tüm metrikler
- [x] Her adımda okunur boyutta görsel
- [x] PyTorch
- [x] Public GitHub reposu
- [x] Kod listesi ve 10-15 sayfa rapor
- Sunum yapılmayacak.

## Veri ayrımı
- **Eğitim:** 1 Mart 2013 - 28 Şubat 2015
- **Doğrulama:** 1 Mart 2015 - 29 Şubat 2016
- **Test:** 1 Mart 2016 - 28 Şubat 2017

İlk 3 yıl %75, son yıl %25 eder. Doğrulama ve test birer tam yıl olduğu için ikisi de dört mevsimi kapsar. Veri karıştırılmaz, çünkü karıştırılırsa model geleceği görmüş olur.

İlk tasarımda doğrulama yalnızca sonbahar ve kıştı. Seçimler kirli mevsime göre yapılmasın diye tam yıla çıkarıldı.

## Modeller
1. **1D-CNN:** kısa süreli desenler
2. **BiLSTM:** zaman içindeki sıra
3. **CNN-BiLSTM:** ikisinin birleşimi, attention yok
4. **CNN-BiLSTM-Attention:** bizim hibrit

```
Girdi (24 saat x 42 özellik)
   -> 1D-CNN        kısa süreli desenler
   -> BiLSTM        zaman içindeki sıra
   -> ATTENTION     hangi geçmiş saat ne kadar önemli
   -> Tam bağlı katman
   -> Sonraki 24 saatin PM2.5 değeri
```

3 ile 4 arasındaki tek fark attention'dır. Böylece attention'ın katkısı doğrudan ölçülür. BiLSTM yalnızca geçmiş pencerenin içinde iki yönlü çalışır, geleceği görmez.

Ayrıca "son değeri tekrarla" ve doğrusal Ridge referans olarak eklendi; 4 yöntemden sayılmaz.

## Metrikler
- **Tahmin:** MAE, RMSE, R², sMAPE; genel ve 1-24 saat için ayrı ayrı
- **Kirli hava uyarısı (75 µg/m³ üstü):** accuracy, precision, recall, F1, karışıklık matrisi

## Klasör yapısı
```
ANN_Project/
  PLAN.md  PROJE.md  README.md  requirements.txt
  models/   cnn.py  bilstm.py  cnn_bilstm.py  cnn_bilstm_attention.py
  data.py  plotstyle.py  eda.py  architecture.py  train.py  tune.py  evaluate.py  test_data.py
  data/  figures/  results/
```
Ham veri `data/beijing.zip` olarak depodadır (CC BY 4.0).
