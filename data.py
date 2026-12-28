"""Veri: indirme, temizleme, özellik mühendisliği, zamana göre ayırma ve pencereler."""
import io
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch

URL = "https://archive.ics.uci.edu/static/public/501/beijing+multi+site+air+quality+data.zip"
ZIP = Path(__file__).parent / "data" / "beijing.zip"

POLLUTANTS = ["PM2.5", "PM10", "SO2", "NO2", "CO", "O3"]
WEATHER = ["TEMP", "PRES", "DEWP", "RAIN", "WSPM"]
NUMERIC = POLLUTANTS + WEATHER
WINDS = ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE",
         "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"]

HORIZON = 24
MAX_WINDOW = 168  # tüm pencere boyları aynı tahmin anlarında kıyaslansın diye
SPLITS = {  # [başlangıç, bitiş)
    "train": ("2013-03-01", "2015-03-01"),
    "val": ("2015-03-01", "2016-03-01"),
    "test": ("2016-03-01", "2017-03-01"),
}


def load_raw():
    """12 istasyonu tek tabloda döndürür; dosya yoksa UCI'den indirir."""
    if not ZIP.exists():
        ZIP.parent.mkdir(exist_ok=True)
        payload = urllib.request.urlopen(URL, timeout=120).read()
        zipfile.ZipFile(io.BytesIO(payload)).testzip()  # yarım inmiş dosyayı kaydetme
        ZIP.write_bytes(payload)
    frames = []
    with zipfile.ZipFile(ZIP) as outer:
        inner_name = next(n for n in outer.namelist() if n.startswith("PRSA2017"))
        with zipfile.ZipFile(io.BytesIO(outer.read(inner_name))) as inner:
            for name in sorted(n for n in inner.namelist() if n.endswith(".csv")):
                frames.append(pd.read_csv(inner.open(name)))
    df = pd.concat(frames, ignore_index=True).drop(columns="No")
    df["time"] = pd.to_datetime(df[["year", "month", "day", "hour"]])
    df = df.sort_values(["station", "time"], ignore_index=True)
    assert not df.duplicated(["station", "time"]).any(), "tekrarlı saat var"
    steps = df.groupby("station")["time"].diff().dropna()
    assert (steps == pd.Timedelta(hours=1)).all(), "saat boşluğu var"
    return df


def is_train(time):
    return time < pd.Timestamp(SPLITS["train"][1])


def clean(df):
    """Eksikleri yalnızca geçmiş değerle doldurur; baştaki boşluklara eğitim medyanı."""
    out = df.copy()
    out["PM2.5_missing"] = df["PM2.5"].isna().astype(float)
    cols = NUMERIC + ["wd"]
    out[cols] = out.groupby("station")[cols].ffill()
    train = df[is_train(df["time"])]
    out[NUMERIC] = out[NUMERIC].fillna(train[NUMERIC].median())
    out["wd"] = out["wd"].fillna(train["wd"].mode()[0])
    return out


def add_features(df):
    """Model girdilerini üretir. Hepsi t anında bilinen bilgilerdir."""
    f = df[NUMERIC].copy()
    angle = df["wd"].map({w: i * 2 * np.pi / 16 for i, w in enumerate(WINDS)})
    f["wind_x"] = df["WSPM"] * np.sin(angle)
    f["wind_y"] = df["WSPM"] * np.cos(angle)
    pm = df.groupby("station")["PM2.5"]
    f["pm_diff1"] = pm.diff().fillna(0.0)
    f["pm_mean24"] = pm.transform(lambda s: s.rolling(24, min_periods=1).mean())
    # Bölgesel görünüm: 12 istasyonun aynı saatteki PM2.5'i. Kirlilik rüzgârla taşındığı için
    # bir istasyondaki değişim diğerinde daha önce görülebilir.
    wide = df.pivot(index="time", columns="station", values="PM2.5").add_prefix("reg_")
    f = f.join(wide.loc[df["time"]].set_axis(df.index))
    scale_cols = list(f.columns)
    # Yılın günü bilerek eklenmedi: doğrulama hatasını artırdı (results/ozellik_denemeleri.json).
    hour = df["time"].dt.hour * 2 * np.pi / 24
    f["hour_sin"], f["hour_cos"] = np.sin(hour), np.cos(hour)
    f["pm_missing"] = df["PM2.5_missing"]
    f = f.join(pd.get_dummies(df["station"], prefix="st", dtype=float))
    return f, scale_cols


class Data:
    """Seriler cihazda tek tensörde durur; pencereler batch sırasında kesilir."""

    def __init__(self, device="cuda"):
        raw = load_raw()
        feats, scale_cols = add_features(clean(raw))
        train = is_train(raw["time"])
        self.mean, self.std = feats.loc[train, scale_cols].mean(), feats.loc[train, scale_cols].std()
        feats[scale_cols] = (feats[scale_cols] - self.mean) / self.std
        assert not feats.isna().any().any()

        self.features = list(feats.columns)
        self.stations = list(raw["station"].unique())
        self.times = pd.DatetimeIndex(raw.loc[raw["station"] == self.stations[0], "time"])
        shape = (len(self.stations), len(self.times))
        self.y_mean, self.y_std = float(self.mean["PM2.5"]), float(self.std["PM2.5"])
        self.device = device
        self.X = torch.tensor(feats.to_numpy("float32").reshape(*shape, -1), device=device)
        # Hedef ham değerdir: doldurulmuş saatler hedefe girmez, NaN kalır.
        y = raw["PM2.5"].to_numpy("float32").reshape(shape)
        self.Y = torch.tensor((y - self.y_mean) / self.y_std, device=device)
        self.origins = {name: self._origins(y, *span) for name, span in SPLITS.items()}

    def _origins(self, y, start, end):
        """Geçerli (istasyon, t) çiftleri: hedef [t, t+24) bölüm içinde ve eksiksiz."""
        lo = max(self.times.searchsorted(pd.Timestamp(start)), MAX_WINDOW)
        hi = self.times.searchsorted(pd.Timestamp(end)) - HORIZON
        t = np.arange(lo, hi + 1)
        bad = np.concatenate([np.zeros((len(y), 1)), np.isnan(y).cumsum(1)], axis=1)
        st, k = np.nonzero(bad[:, t + HORIZON] - bad[:, t] == 0)
        return torch.tensor(np.stack([st, t[k]], 1), device=self.device)

    def batch(self, origins, window):
        """Girdi [t-window, t), hedef [t, t+24)."""
        st, t = origins[:, :1], origins[:, 1:]
        past = t + torch.arange(-window, 0, device=self.device)
        future = t + torch.arange(HORIZON, device=self.device)
        return self.X[st, past], self.Y[st, future]

    def to_ug(self, y):
        """Ölçekli değeri µg/m³'e çevirir."""
        return y * self.y_std + self.y_mean
