# Pekin'de 24 Saatlik PM2.5 Tahmini

Son 24 saatin hava kirliliği ve hava durumu verisinden sonraki 24 saatin PM2.5 değerini tahmin eden dört derin öğrenme modeli. Önerilen model hibrit **CNN-BiLSTM-Attention**. Tamamı PyTorch ile yazıldı.

![Hibrit mimari](figures/25_hibrit_mimari.png)

## Sonuçlar

Hiç kullanılmamış test yılı (Mart 2016 - Şubat 2017), 3 tohum ortalaması:

| Model | Dosya | RMSE (µg/m³) | MAE | R² | F1 (75 µg/m³ eşiği) |
|---|---|---|---|---|---|
| 1D-CNN | `models/cnn.py` | 61,89 | 38,73 | 0,461 | 0,706 |
| BiLSTM | `models/bilstm.py` | 60,89 | 38,38 | 0,479 | 0,715 |
| CNN-BiLSTM | `models/cnn_bilstm.py` | 60,77 | 38,55 | 0,481 | 0,710 |
| **CNN-BiLSTM-Attention** | `models/cnn_bilstm_attention.py` | **60,52** | **38,09** | **0,485** | 0,711 |
| Referans: Ridge (doğrusal) | `evaluate.py` | 60,52 | 39,15 | 0,485 | 0,715 |
| Referans: son değeri tekrarla | `evaluate.py` | 71,25 | 42,31 | 0,286 | 0,665 |

Hibrit, dört model içinde en düşük ortalama hatayı verdi. BiLSTM ve CNN-BiLSTM ile farkı küçük ve kesin değil, Ridge ile RMSE'de berabere. Ayrıntılar `results/` klasöründe.

![Karşılaştırma](figures/17_karsilastirma.png)

## Veri

[UCI Beijing Multi-Site Air Quality](https://archive.ics.uci.edu/dataset/501/beijing+multi+site+air+quality+data): 12 istasyon, saatlik, 420.768 satır (DOI 10.24432/C5RK5G, CC BY 4.0). Depoda `data/beijing.zip` olarak değiştirilmeden bulunur; silinirse `data.py` UCI'den indirir.

Ayrım zamana göre: 2 yıl eğitim, 1 yıl doğrulama, 1 yıl test.

## Çalıştırma

Python 3.12 ve CUDA destekli bir ekran kartı gerekir.

```bash
python -m venv .venv
.venv/Scripts/activate
pip install -r requirements.txt

python test_data.py      # veri sızıntısı ve pencere testleri
python eda.py            # veri analizi grafikleri
bash run_all.sh          # pencere deneyi, eğitim, Optuna, yeniden eğitim
python evaluate.py test  # metrikler ve sonuç grafikleri
python architecture.py   # mimari şemaları
```

Eğitilmiş ağırlıklar `results/runs/` altındadır, bu yüzden `evaluate.py` eğitim yapmadan çalışır. Sonucu olan koşular atlanır; sıfırdan eğitmek için `results/runs/` klasörünü boşaltın.

## Dosyalar

| Dosya | Görevi |
|---|---|
| `models/` | Dört algoritma, her biri ayrı dosyada |
| `data.py`, `test_data.py` | Temizleme, özellikler, ayrım, pencereler ve testleri |
| `train.py` | Eğitim döngüsü, early stopping, pencere deneyi |
| `tune.py` | Optuna: hibrit için 30, diğerleri için 20'şer deneme |
| `evaluate.py` | Metrikler, belirsizlik, sonuç grafikleri |
| `figures/`, `results/` | Tüm görseller ve sayısal sonuçlar |
| `architecture.py`, `eda.py`, `plotstyle.py` | Mimari şemaları, veri analizi, ortak grafik görünümü |
