"""Veri sızıntısı ve pencere kontrolleri. Çalıştır: python test_data.py"""
import numpy as np
import pandas as pd
import torch

from data import HORIZON, NUMERIC, SPLITS, Data, add_features, clean, load_raw

raw = load_raw()
d = Data("cpu")
assert len(raw) == 420_768 and len(d.stations) == 12

# 1) Ölçekleme istatistikleri yalnızca eğitim döneminden
train = raw["time"] < SPLITS["train"][1]
assert np.isclose(d.y_mean, clean(raw).loc[train, "PM2.5"].mean())

# 2) Geleceği bozmak geçmiş özellikleri değiştirmemeli (doldurma, fark, ortalama dahil)
cut = pd.Timestamp("2015-06-01")
broken = raw.copy()
broken.loc[broken["time"] >= cut, NUMERIC] = 9999.0
a, b = add_features(clean(raw))[0], add_features(clean(broken))[0]
past = raw["time"] < cut
pd.testing.assert_frame_equal(a[past], b[past])

# 3) Bölümlerin hedef saatleri çakışmıyor ve kendi tarihlerinde kalıyor
for name, (start, end) in SPLITS.items():
    t = d.origins[name][:, 1].numpy()
    assert d.times[t.min()] >= pd.Timestamp(start)
    assert d.times[t.max() + HORIZON - 1] < pd.Timestamp(end)

# 4) Bir pencere ham tablodan elle kurulanla aynı
origin = d.origins["val"][5000:5001]
st, t = origin[0].tolist()
x, y = d.batch(origin, 72)
one = raw[raw["station"] == d.stations[st]].reset_index(drop=True)
assert x.shape == (1, 72, len(d.features)) and y.shape == (1, HORIZON)
np.testing.assert_allclose(d.to_ug(y[0]), one["PM2.5"][t:t + HORIZON], rtol=1e-3)
filled = one["PM2.5"].ffill()[t - 72:t]
np.testing.assert_allclose(d.to_ug(x[0, :, 0]), filled, rtol=1e-3, atol=1e-2)

# 5) Hiçbir hedefte eksik değer yok
for name, o in d.origins.items():
    for part in o.split(50_000):
        assert not torch.isnan(d.batch(part, 1)[1]).any()
    print(f"{name:5s} {len(o):7d} pencere")
print("özellik sayısı:", len(d.features))
print("TÜM TESTLER GEÇTİ")
