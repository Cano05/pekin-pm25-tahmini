"""Veriyi tanıma ve ön işleme görselleri. Çalıştır: python eda.py"""
import json

import matplotlib.dates as mdates
import numpy as np
import pandas as pd

from data import HORIZON, NUMERIC, SPLITS, Data, clean, load_raw
from plotstyle import (BLUE, DIV, INK, MUTED, ORANGE, SEQ, SPLIT_COLORS, WIDTH,
                       FIG, plt, save)

raw = load_raw()
filled = clean(raw)
UNIT = "PM2.5 (µg/m³)"
LIMIT = 75
summary = {}

# 1) Eksik veri: istasyon x sütun
miss = raw.groupby("station")[NUMERIC + ["wd"]].agg(lambda s: s.isna().mean() * 100)
fig, ax = plt.subplots(figsize=(WIDTH, 4.2))
im = ax.imshow(miss, cmap=SEQ, aspect="auto", vmin=0)
for i, j in np.ndindex(miss.shape):
    v = miss.iat[i, j]
    ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=8,
            color="white" if v > miss.to_numpy().max() * 0.6 else INK)
ax.set_xticks(range(miss.shape[1]), miss.columns, rotation=45, ha="right")
ax.set_yticks(range(len(miss)), miss.index)
ax.grid(False)
ax.set_title("Eksik veri oranı (%)")
fig.colorbar(im, label="%")
save(fig, "01_eksik_veri")

# 2) PM2.5 dağılımı
pm = raw["PM2.5"].dropna()
fig, ax = plt.subplots(figsize=(WIDTH, 2.8))
ax.hist(pm.clip(upper=400), bins=80, color=BLUE)
ax.axvline(pm.median(), color=INK, lw=1.2)
ax.axvline(LIMIT, color=INK, lw=1.2, ls="--")
top = ax.get_ylim()[1]
ax.text(LIMIT + 6, top * 0.96, f"düz çizgi: medyan {pm.median():.0f}\nkesikli çizgi: kirli hava eşiği {LIMIT}", va="top")
ax.set(xlabel=f"{UNIT}, 400 üstü son sütunda", ylabel="Saat sayısı", title="PM2.5 dağılımı sağa çarpık")
save(fig, "02_pm25_dagilimi")

# 3) Dört yıl: istasyon ortalaması, günlük
daily = raw.groupby("time")["PM2.5"].mean().resample("D").mean()
fig, ax = plt.subplots(figsize=(WIDTH, 2.8))
ax.plot(daily, color="#9dc8f7", lw=0.8, label="Günlük ortalama")
ax.plot(daily.rolling(30, center=True).mean(), color="#0f4a96", label="30 günlük ortalama")
ax.set(ylabel=UNIT, title="12 istasyon ortalaması, 2013-2017")
ax.legend(loc="upper left", ncols=2)
save(fig, "03_zaman_serisi")

# 4) Saat ve ay desenleri
fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.7), sharey=True)
hourly = raw.groupby(raw["time"].dt.hour)["PM2.5"].mean()
monthly = raw.groupby(raw["time"].dt.month)["PM2.5"].mean()
axes[0].plot(hourly, color=BLUE)
axes[0].set(xlabel="Günün saati", ylabel=f"Ortalama {UNIT}", title="Gün içi", xticks=range(0, 24, 4))
axes[1].bar(monthly.index, monthly, color=BLUE, width=0.75)
axes[1].set(xlabel="Ay", title="Yıl içi", xticks=range(1, 13))
axes[0].set_ylim(0)
save(fig, "04_saat_ay_deseni")

# 5) İstasyonlar
order = raw.groupby("station")["PM2.5"].median().sort_values().index
fig, ax = plt.subplots(figsize=(WIDTH, 3.6))
ax.boxplot([raw.loc[raw["station"] == s, "PM2.5"].dropna() for s in order], orientation="horizontal",
           tick_labels=list(order), showfliers=False, patch_artist=True, widths=0.6,
           boxprops=dict(facecolor="#9dc8f7", edgecolor=BLUE), medianprops=dict(color=INK),
           whiskerprops=dict(color=BLUE), capprops=dict(color=BLUE))
ax.set(xlabel=UNIT, title="İstasyonlara göre PM2.5 (aykırı değerler gizli)")
save(fig, "05_istasyonlar")

# 6) Korelasyon
corr = raw[NUMERIC].corr()
fig, ax = plt.subplots(figsize=(WIDTH, 4.8))
im = ax.imshow(corr, cmap=DIV, vmin=-1, vmax=1)
for i, j in np.ndindex(corr.shape):
    ax.text(j, i, f"{corr.iat[i, j]:.2f}", ha="center", va="center", fontsize=9.5,
            color="white" if abs(corr.iat[i, j]) > 0.75 else INK)
ax.set_xticks(range(len(corr)), corr.columns, rotation=45, ha="right", fontsize=11)
ax.set_yticks(range(len(corr)), corr.columns, fontsize=11)
ax.grid(False)
ax.set_title("Değişkenler arası korelasyon (Pearson)")
fig.colorbar(im)
save(fig, "06_korelasyon")

# 7) Otokorelasyon: pencere boyu adaylarının gerekçesi
hourly_mean = raw.groupby("time")["PM2.5"].mean().interpolate()
hourly_mean = hourly_mean[: SPLITS["train"][1]].iloc[:-1]  # yalnızca eğitim dönemi
lags = np.arange(0, 193)
acf = np.array([hourly_mean.autocorr(int(k)) if k else 1.0 for k in lags])
fig, ax = plt.subplots(figsize=(WIDTH, 2.8))
ax.plot(lags, acf, color=BLUE)
for w in (24, 48, 72, 168):
    ax.plot(w, acf[w], "o", color=BLUE, ms=7, mec="white", mew=1.5)
    ax.annotate(f"{w} saat: {acf[w]:.2f}", (w, acf[w]), xytext=(4, 9), textcoords="offset points")
ax.axhline(0, color=MUTED, lw=0.8)
ax.set(xlabel="Kaç saat öncesi", ylabel="Otokorelasyon", xticks=range(0, 193, 24),
       title="Geçmişin etkisi zamanla azalıyor (eğitim dönemi)")
save(fig, "07_otokorelasyon")

# 8) Doldurma örneği: 6-24 saatlik gerçek bir boşluk
gap_id = raw["PM2.5"].notna().cumsum()
gaps = raw[raw["PM2.5"].isna()].groupby(["station", gap_id]).agg(start=("time", "min"), n=("time", "size"))
pick = gaps[gaps["n"].between(8, 16)].iloc[0]
name = gaps[gaps["n"].between(8, 16)].index[0][0]
a, b = pick["start"] - pd.Timedelta(hours=36), pick["start"] + pd.Timedelta(hours=48)
sel = (raw["station"] == name) & raw["time"].between(a, b)
fig, ax = plt.subplots(figsize=(WIDTH, 2.6))
gap = filled.loc[sel, "PM2.5"].where(raw.loc[sel, "PM2.5"].isna())
ax.plot(filled.loc[sel, "time"], gap, color=ORANGE, ls="none", marker="o", ms=4, label="Doldurulan")
ax.plot(raw.loc[sel, "time"], raw.loc[sel, "PM2.5"], color=BLUE, label="Ölçülen")
ax.xaxis.set_major_formatter(mdates.DateFormatter("%d.%m %H:%M"))
ax.xaxis.set_major_locator(mdates.HourLocator(byhour=[0, 12]))
plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
ax.set(ylabel=UNIT, title=f"Eksik doldurma örneği: {name}, {pick['n']} saatlik boşluk")
ax.legend()
save(fig, "08_doldurma")

# 9) Ölçekleme öncesi/sonrası
d = Data("cpu")
cols = ["PM2.5", "CO", "TEMP", "PRES"]
scaled = (filled[cols] - d.mean[cols]) / d.std[cols]
fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.7))
for ax, frame, title in ((axes[0], filled[cols], "Ölçekleme öncesi"), (axes[1], scaled, "Ölçekleme sonrası")):
    ax.boxplot([frame[c] for c in cols], tick_labels=cols, showfliers=False, patch_artist=True, widths=0.55,
               boxprops=dict(facecolor="#9dc8f7", edgecolor=BLUE), medianprops=dict(color=INK),
               whiskerprops=dict(color=BLUE), capprops=dict(color=BLUE))
    ax.set_title(title)
axes[0].set_ylabel("Kendi birimi")
axes[1].set_ylabel("Standart sapma")
save(fig, "09_olcekleme")

# 10) Zamana göre ayrım
names = dict(train="Eğitim", val="Doğrulama", test="Test")
fig, ax = plt.subplots(figsize=(WIDTH, 2.8))
for key, (start, end) in SPLITS.items():
    part = daily[start:end].iloc[:-1] if key != "test" else daily[start:]
    ax.plot(part, color=SPLIT_COLORS[names[key]], lw=0.9)
    share = len(part) / len(daily) * 100
    mid = part.index[len(part) // 2]
    ax.text(mid, daily.max() * 1.16, f"{names[key]}\n%{share:.0f}", ha="center", va="top", fontweight="bold")
    if key != "train":
        ax.axvline(pd.Timestamp(start), color=INK, lw=1)
ax.set_ylim(0, daily.max() * 1.2)
ax.set(ylabel=UNIT, title="Ayrım tarihe göre: ilk 3 yıl (%75) seçim, son yıl (%25) test")
save(fig, "10_ayrim")

# 11) Pencere şeması, gerçek veriyle
origin = d.origins["train"][3000]
st, t = origin.tolist()
series = d.to_ug(d.Y[st, t - 48:t + 36]).numpy()
hours = np.arange(-48, 36)
fig, ax = plt.subplots(figsize=(WIDTH, 2.8))
ax.axvspan(-24, 0, color=BLUE, alpha=0.10, lw=0)
ax.axvspan(0, HORIZON, color=ORANGE, alpha=0.14, lw=0)
ax.plot(hours, series, color=MUTED, lw=1.4)
ax.set_ylim(0, np.nanmax(series) * 1.3)
ax.text(-12, np.nanmax(series) * 1.26, "Girdi:\nson 24 saat", ha="center", va="top", fontweight="bold")
ax.text(HORIZON / 2, np.nanmax(series) * 1.26, "Hedef:\n24 saat", ha="center", va="top", fontweight="bold")
ax.axvline(0, color=INK, lw=1.2)
ax.set(xlabel="Tahmin anına göre saat", ylabel=UNIT, xticks=range(-48, 37, 12),
       title="Kayan pencere: her saat bir adım ilerler")
save(fig, "11_pencere")

# Raporda kullanılacak sayılar
summary = {
    "satir": len(raw), "istasyon": raw["station"].nunique(),
    "pm25": {k: round(float(v), 2) for k, v in pm.describe().items()},
    "pm25_eksik_yuzde": round(float(raw["PM2.5"].isna().mean() * 100), 2),
    "en_uzun_bosluk_saat": int(gaps["n"].max()),
    "esik_ustu_yuzde": round(float((pm > LIMIT).mean() * 100), 2),
    "en_kirli_ay": int(monthly.idxmax()), "en_temiz_ay": int(monthly.idxmin()),
    "acf": {str(w): round(float(acf[w]), 3) for w in (24, 48, 72, 168)},
    "pencere_sayisi": {k: len(v) for k, v in d.origins.items()},
    "ozellik_sayisi": len(d.features), "ozellikler": d.features,
}
out = FIG.parent / "results"
out.mkdir(exist_ok=True)
(out / "eda.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(summary, ensure_ascii=False, indent=2))
