"""Metrikler ve sonuç grafikleri. Çalıştır: python evaluate.py [val|test]

Test bölümü yalnızca bütün seçimler (pencere, Optuna) bittikten sonra açılır.
"""
import json
import sys

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)

from data import HORIZON, Data
from plotstyle import BLUE, INK, MODEL_COLORS, MUTED, ORANGE, SEQ, WIDTH, plt, save
from train import MODELS, OURS, RESULTS, RUNS, SEEDS, build

LIMIT = 75.0  # µg/m³, "kirli hava" eşiği
STAGES = {"default": "Optuna öncesi", "tuned": "Optuna sonrası"}


def metrics(y, p):
    """y, p: (pencere, 24) µg/m³."""
    err = p - y
    hit, warn = (y > LIMIT).ravel(), (p > LIMIT).ravel()
    return dict(
        MAE=float(np.abs(err).mean()), RMSE=float(np.sqrt((err ** 2).mean())),
        R2=float(1 - (err ** 2).sum() / ((y - y.mean()) ** 2).sum()),
        sMAPE=float((2 * np.abs(err) / (np.abs(y) + np.abs(p))).mean() * 100), Bias=float(err.mean()),
        Accuracy=float(accuracy_score(hit, warn)), Precision=float(precision_score(hit, warn)),
        Recall=float(recall_score(hit, warn)), F1=float(f1_score(hit, warn)),
        ROC_AUC=float(roc_auc_score(hit, p.ravel())),
        RMSE_h=np.sqrt((err ** 2).mean(0)).round(3).tolist(), MAE_h=np.abs(err).mean(0).round(3).tolist(),
        R2_h=(1 - (err ** 2).sum(0) / ((y - y.mean(0)) ** 2).sum(0)).round(4).tolist())


@torch.no_grad()
def predict(model, data, origins, window):
    model.eval()
    out = [model(data.batch(part, window)[0]) for part in origins.split(1024)]
    # Derişim negatif olamaz.
    return data.to_ug(torch.cat(out)).clamp(min=0).cpu().numpy().astype("float64")


def load(tag, data):
    info = json.loads((RUNS / f"{tag}.json").read_text(encoding="utf-8"))
    model = build(info["model"], len(data.features), info["cfg"]).to(data.device)
    model.load_state_dict(torch.load(RUNS / f"{tag}.pt", weights_only=True))
    return model, info


def truth(data, origins):
    return data.to_ug(torch.cat([data.batch(p, 1)[1] for p in origins.split(1024)])).cpu().numpy().astype("float64")


def persistence(data, origins):
    """Referans: 24 saatin tamamı için son ölçülen değer."""
    last = data.to_ug(data.X[origins[:, 0], origins[:, 1] - 1, 0]).cpu().numpy().astype("float64")
    return np.repeat(last[:, None], HORIZON, 1)


def ridge(data, origins, window=24, future=False):
    """Referans: doğrusal model. Ceza katsayısı doğrulama verisinde seçilir.

    future=True yalnızca üst sınır analizidir: gerçekte bilinemeyecek olan gelecek 24 saatin
    ölçülmüş hava durumunu da kullanır, bu yüzden modellerle kıyaslanmaz.
    """
    weather = [data.features.index(c) for c in ("TEMP", "PRES", "DEWP", "RAIN", "WSPM", "wind_x", "wind_y")]

    def flat(o):
        x = data.batch(o, window)[0].flatten(1)
        if future:
            t = o[:, 1:] + torch.arange(HORIZON, device=data.device)
            x = torch.cat([x, data.X[o[:, :1], t][..., weather].flatten(1)], 1)
        return torch.cat([x, torch.ones(len(x), 1, device=data.device)], 1).double()

    train, val = data.origins["train"][::4], data.origins["val"][::4]
    A, B = flat(train), data.batch(train, 1)[1].double()
    Av, Bv = flat(val), data.batch(val, 1)[1].double()
    gram, cross, eye = A.T @ A, A.T @ B, torch.eye(A.shape[1], device=data.device).double()
    fits = [torch.linalg.solve(gram + lam * eye, cross) for lam in (1e2, 1e3, 1e4, 1e5)]
    w = min(fits, key=lambda c: ((Av @ c - Bv) ** 2).mean().item())
    out = torch.cat([flat(p) @ w for p in origins.split(1024)])
    return data.to_ug(out).clamp(min=0).cpu().numpy()


def uncertainty(data, origins, errors, split, n=5000):
    """Hibrit eksi diğerleri RMSE farkının %95 aralığı: haftalar bütün hâlinde yeniden örneklenir.

    Komşu saatler ve istasyonlar birbirine çok benzediği için tek tek pencere örneklemek aralığı
    olduğundan dar gösterirdi. errors: ad -> pencere başına ortalama kare hata.
    """
    week = (origins[:, 1] // 168).cpu().numpy()
    week -= week.min()
    count = np.bincount(week)
    sums = {k: np.bincount(week, e) for k, e in errors.items()}
    pick = np.random.default_rng(0).integers(0, len(count), (n, len(count)))
    rmse = {k: np.sqrt(v[pick].sum(1) / count[pick].sum(1)) for k, v in sums.items()}
    ours = rmse[f"tuned/{OURS}"]
    out = {}
    for k, v in rmse.items():
        if k != f"tuned/{OURS}":
            lo, hi = np.percentile(ours - v, [2.5, 97.5])
            point = np.sqrt(errors[f"tuned/{OURS}"].mean()) - np.sqrt(errors[k].mean())
            out[k] = dict(fark=float(point), alt=float(lo), ust=float(hi))
            print(f"hibrit - {k:32s} {point:+.2f}  [%95: {lo:+.2f}, {hi:+.2f}]")
    (RESULTS / f"belirsizlik_{split}.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")


def score_all(data, split):
    origins = data.origins[split]
    y = truth(data, origins)
    base = {"persistence": persistence(data, origins), "ridge": ridge(data, origins)}
    errors = {k: ((p - y) ** 2).mean(1) for k, p in base.items()}
    result = {**{k: metrics(y, p) for k, p in base.items()},
              "ridge+gelecek hava (üst sınır)": metrics(y, ridge(data, origins, future=True))}
    preds = {}
    for stage in STAGES:
        for name in MODELS:
            rows = []
            for s in SEEDS:
                model, info = load(f"{stage}_{name}_s{s}", data)
                p = predict(model, data, origins, info["window"])
                rows.append(metrics(y, p))
                errors[f"{stage}/{name}"] = errors.get(f"{stage}/{name}", 0) + ((p - y) ** 2).mean(1) / len(SEEDS)
                if s == 0:
                    preds[stage, name] = p  # grafikler için ilk tohum
            result[f"{stage}/{name}"] = rows
    (RESULTS / f"metrics_{split}.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    uncertainty(data, origins, errors, split)
    table = []
    for key, rows in result.items():
        rows = rows if isinstance(rows, list) else [rows]
        row = {"model": key}
        for m in [k for k in rows[0] if not k.endswith("_h")]:
            v = [r[m] for r in rows]
            row[m], row[m + "_std"] = np.mean(v), np.std(v, ddof=1) if len(v) > 1 else 0.0
        table.append(row)
    table = pd.DataFrame(table).set_index("model")
    table.to_csv(RESULTS / f"metrics_{split}.csv")
    print(table[[c for c in table if not c.endswith("_std")]].round(3).to_string())
    return y, preds, result


# ---------------------------------------------------------------- grafikler

def fig_windows():
    w = json.loads((RESULTS / "window.json").read_text(encoding="utf-8"))
    sizes = list(w["rmse"])
    fig, ax = plt.subplots(figsize=(WIDTH, 2.7))
    for i, k in enumerate(sizes):
        ax.plot([i] * len(w["rmse"][k]), w["rmse"][k], "o", color="#9dc8f7", ms=6,
                label="Tek koşu" if i == 0 else None)
    ax.plot(range(len(sizes)), [w["ortalama"][k] for k in sizes], "-o", color=BLUE, ms=8, label="3 koşu ortalaması")
    for i, k in enumerate(sizes):
        ax.annotate(f"{w['ortalama'][k]:.2f}", (i, w["ortalama"][k]), xytext=(11, -12), textcoords="offset points")
    ax.set_xlim(-0.3, len(sizes) - 0.5)
    ax.set_xticks(range(len(sizes)), [f"{k} saat" for k in sizes])
    ax.set(ylabel="Doğrulama RMSE (µg/m³)", title=f"Pencere boyutu deneyi: seçilen {w['secilen']} saat")
    ax.legend(loc="upper left")
    save(fig, "12_pencere_deneyi")


def fig_losses(stage, number):
    fig, axes = plt.subplots(2, 2, figsize=(WIDTH, 4.6), sharey=True)
    for ax, name in zip(axes.flat, MODELS):
        info = json.loads((RUNS / f"{stage}_{name}_s0.json").read_text(encoding="utf-8"))
        h = pd.DataFrame(info["history"])
        ax.plot(h["epoch"], h["train"], color=BLUE, label="Eğitim")
        ax.plot(h["epoch"], h["val"], color=ORANGE, label="Doğrulama")
        ax.axvline(info["best_epoch"], color=INK, lw=1, ls="--", label="Seçilen epoch")
        ax.set_title(name)
        ax.xaxis.get_major_locator().set_params(integer=True)
    for ax in axes[1]:
        ax.set_xlabel("Epoch")
    for ax in axes[:, 0]:
        ax.set_ylabel("Loss (MSE)")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside lower center", ncols=3)
    save(fig, f"{number}_loss_{stage}")


def fig_optuna():
    fig, axes = plt.subplots(2, 2, figsize=(WIDTH, 4.6), sharey=True)
    for ax, name in zip(axes.flat, MODELS):
        t = pd.read_csv(RESULTS / f"optuna_{name}.csv")
        rmse = t["value"]
        done = t["state"] == "COMPLETE"
        ax.plot(t["number"][done], rmse[done], "o", color=BLUE, ms=5, label="Tamamlanan deneme")
        ax.plot(t["number"][~done], rmse[~done], "x", color=MUTED, ms=5, label="Erken budanan")
        ax.step(t["number"], rmse.where(done).cummin().ffill(), where="post", color=ORANGE, label="O ana kadarki en iyi")
        ax.set_title(f"{name}\n{len(t)} deneme")
    lo = min(pd.read_csv(RESULTS / f"optuna_{n}.csv")["value"].min() for n in MODELS)
    axes[0, 0].set_ylim(lo - 0.5, lo + 2.5)  # çok kötü denemeler ölçeği bozmasın
    for ax in axes[1]:
        ax.set_xlabel("Deneme")
    for ax in axes[:, 0]:
        ax.set_ylabel("Doğrulama RMSE\n(3 tohum ort.)")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside lower center", ncols=3)
    save(fig, "15_optuna_gecmisi")

    imp = json.loads((RESULTS / f"optuna_{OURS}.json").read_text(encoding="utf-8"))["onem"]
    items = sorted(imp.items(), key=lambda kv: kv[1])
    fig, ax = plt.subplots(figsize=(WIDTH, 2.6))
    ax.barh([k for k, _ in items], [v for _, v in items], color=BLUE, height=0.65)
    for i, (_, v) in enumerate(items):
        ax.text(v + 0.005, i, f"{v:.2f}", va="center")
    ax.set(xlabel="Önem payı", title="Hibrit modelde hiperparametre önemi")
    ax.grid(axis="y", visible=False)
    save(fig, "16_optuna_onem")


def fig_compare(result):
    names = list(MODELS)
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 3.4), sharey=True)
    values = [r["RMSE"] for k, v in result.items() if isinstance(v, list) for r in v]
    for ax, (stage, title) in zip(axes, STAGES.items()):
        for i, name in enumerate(names):
            v = [r["RMSE"] for r in result[f"{stage}/{name}"]]
            ax.plot(v, [i] * len(v), "o", color=MODEL_COLORS[name], ms=7, mec="white", mew=1)
            ax.plot([np.mean(v)] * 2, [i - 0.25, i + 0.25], color=INK, lw=1.8)
            ax.annotate(f"{np.mean(v):.2f}", (np.mean(v), i - 0.3), ha="center", va="bottom",
                        bbox=dict(fc="white", ec="none", pad=1))
        ax.set(title=title, xlabel="RMSE (µg/m³)")
        ax.axvline(result["ridge"]["RMSE"], color=MUTED, lw=1.2, ls=":", label="Ridge (doğrusal referans)")
        values.append(result["ridge"]["RMSE"])
        pad = (max(values) - min(values)) * 0.15
        ax.set_xlim(min(values) - pad, max(values) + pad)
    axes[0].set_yticks(range(len(names)), names)
    axes[0].set_ylim(len(names) - 0.5, -0.7)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center")
    save(fig, "17_karsilastirma")


def fig_horizon(result):
    fig, ax = plt.subplots(figsize=(WIDTH, 3.2))
    hours = np.arange(1, HORIZON + 1)
    ax.plot(hours, result["persistence"]["RMSE_h"], color=MUTED, ls="--", label="Son değeri tekrarla (referans)")
    ax.plot(hours, result["ridge"]["RMSE_h"], color=INK, ls=":", label="Ridge (doğrusal referans)")
    for name in MODELS:
        ax.plot(hours, np.mean([r["RMSE_h"] for r in result[f"tuned/{name}"]], 0), color=MODEL_COLORS[name], label=name)
    ax.set(xlabel="Kaç saat sonrası", ylabel="RMSE (µg/m³)", xticks=[1, 4, 8, 12, 16, 20, 24],
           title="Uzak saatleri tahmin etmek daha zor")
    ax.set_ylim(0)
    ax.legend(loc="lower right")
    save(fig, "18_ufuk_hatasi")


def fig_series(data, y, preds, split):
    """Bir istasyonda 30 gün: 1 ve 24 saat sonrası tahminleri."""
    o = data.origins[split].cpu().numpy()
    start = data.times.searchsorted(pd.Timestamp("2016-12-01" if split == "test" else "2015-12-01"))
    sel = (o[:, 0] == 0) & (o[:, 1] >= start) & (o[:, 1] < start + 24 * 30)
    p = preds["tuned", OURS]
    fig, axes = plt.subplots(2, 1, figsize=(WIDTH, 4.6), sharey=True)
    for ax, h in zip(axes, (1, 24)):
        s = pd.DataFrame({"y": y[sel, h - 1], "p": p[sel, h - 1]}, index=data.times[o[sel, 1] + h - 1]).asfreq("h")
        ax.plot(s["y"], color=MUTED, lw=1.4, label="Gerçek")
        ax.plot(s["p"], color=ORANGE, lw=1.4, label="Tahmin")
        ax.set(title=f"{h} saat sonrası", ylabel="PM2.5 (µg/m³)")
        ax.xaxis.set_major_formatter(plt.matplotlib.dates.DateFormatter("%d.%m"))
    axes[0].legend(ncols=2)
    save(fig, "19_gercek_tahmin")


def fig_scatter(y, preds):
    fig, axes = plt.subplots(2, 2, figsize=(WIDTH, 5.6), sharex=True, sharey=True)
    for ax, name in zip(axes.flat, MODELS):
        im = ax.hexbin(y.ravel(), preds["tuned", name].ravel(), gridsize=45, extent=(0, 500, 0, 500),
                       bins="log", cmap=SEQ, mincnt=1)
        ax.plot([0, 500], [0, 500], color=INK, lw=1, ls="--")
        ax.set_title(name)
    for ax in axes[1]:
        ax.set_xlabel("Gerçek (µg/m³)")
    for ax in axes[:, 0]:
        ax.set_ylabel("Tahmin (µg/m³)")
    fig.colorbar(im, ax=axes, label="Saat sayısı (log)")
    save(fig, "20_sacilim")


def fig_confusion(y, preds):
    fig, axes = plt.subplots(2, 2, figsize=(WIDTH, 5.0))
    labels = ["Temiz", "Kirli"]
    for ax, name in zip(axes.flat, MODELS):
        cm = confusion_matrix((y > LIMIT).ravel(), (preds["tuned", name] > LIMIT).ravel(), normalize="true")
        ax.imshow(cm, cmap=SEQ, vmin=0, vmax=1)
        for i, j in np.ndindex(2, 2):
            ax.text(j, i, f"%{cm[i, j] * 100:.1f}", ha="center", va="center", fontsize=11,
                    color="white" if cm[i, j] > 0.55 else INK)
        ax.set_xticks([0, 1], labels)
        ax.set_yticks([0, 1], labels)
        ax.set(xlabel="Tahmin", ylabel="Gerçek", title=name)
        ax.grid(False)
    save(fig, "21_karisiklik")


@torch.no_grad()
def fig_attention(data, split):
    model, info = load(f"tuned_{OURS}_s0", data)
    model.eval()
    w, origins = info["window"], data.origins[split]
    weights = torch.cat([model(data.batch(p, w)[0], return_weights=True)[1] for p in origins.split(1024)])
    ago = np.arange(-w, 0)
    hour = torch.tensor(data.times.hour.to_numpy(), device=data.device)[origins[:, 1]]
    grid = torch.stack([weights[hour == h].mean(0) for h in range(24)]).cpu().numpy() * 100
    fig, axes = plt.subplots(2, 1, figsize=(WIDTH, 5.0), height_ratios=[1, 1.5], sharex=True)
    axes[0].plot(ago, weights.mean(0).cpu().numpy() * 100, color=BLUE)
    axes[0].axhline(100 / w, color=MUTED, lw=1, ls="--")
    axes[0].set_ylim(0)
    axes[0].set(ylabel="Ağırlık (%)", title="Ortalama attention ağırlığı (kesikli: eşit dağılım)")
    im = axes[1].imshow(grid, aspect="auto", cmap=SEQ, vmin=0, extent=(-w - 0.5, -0.5, 23.5, -0.5))
    axes[1].grid(False)
    axes[1].set(xlabel="Tahmin anından kaç saat önce", ylabel="Tahminin yapıldığı saat", yticks=range(0, 24, 6),
                title="Tahmin saatine göre ağırlıklar")
    fig.colorbar(im, ax=axes[1], label="%")
    save(fig, "22_attention")
    clock = (hour[:, None] + torch.arange(-w, 0, device=data.device)) % 24  # her ağırlığın gerçek saati
    by_clock = [float(weights[clock == h].mean() * 100) for h in range(24)]
    share = {f"son_{k}_saat": round(float(weights[:, -k:].sum(1).mean() * 100), 2) for k in (1, 6, 12, 24) if k <= w}
    share["gercek_saate_gore"] = [round(v, 2) for v in by_clock]
    (RESULTS / "attention.json").write_text(json.dumps(share, indent=1), encoding="utf-8")
    print("attention payı (%):", share)


def fig_overfit(data, test_result):
    """Aynı modelin üç bölümdeki hatası: makas ne kadar açıksa aşırı öğrenme o kadar fazla."""
    rows = {}
    parts = {"Eğitim": data.origins["train"][::5], "Doğrulama": data.origins["val"]}
    truths = {k: truth(data, o) for k, o in parts.items()}
    for stage in STAGES:
        for name in MODELS:
            vals = {k: [] for k in parts}
            for s in SEEDS:
                model, info = load(f"{stage}_{name}_s{s}", data)
                for k, o in parts.items():
                    p = predict(model, data, o, info["window"])
                    vals[k].append(float(np.sqrt(((p - truths[k]) ** 2).mean())))
            rows[f"{stage}/{name}"] = {k: float(np.mean(v)) for k, v in vals.items()}
            rows[f"{stage}/{name}"]["Test"] = float(np.mean([r["RMSE"] for r in test_result[f"{stage}/{name}"]]))
    (RESULTS / "overfit.json").write_text(json.dumps(rows, indent=1, ensure_ascii=False), encoding="utf-8")
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 3.4), sharex=True, sharey=True)
    colors = {"Eğitim": BLUE, "Doğrulama": ORANGE, "Test": "#00b894"}
    for ax, (stage, title) in zip(axes, STAGES.items()):
        for i, name in enumerate(MODELS):
            r = rows[f"{stage}/{name}"]
            ax.plot([min(r.values()), max(r.values())], [i, i], color="#cccccc", lw=2, zorder=1)
            for k, v in r.items():
                ax.plot(v, i, "o", color=colors[k], ms=8, mec="white", mew=1, label=k if i == 0 else None)
        ax.set(title=title, xlabel="RMSE (µg/m³)")
    axes[0].set_yticks(range(len(MODELS)), list(MODELS))
    axes[0].set_ylim(len(MODELS) - 0.5, -0.5)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=3)
    save(fig, "23_overfit")


if __name__ == "__main__":
    split = sys.argv[1] if len(sys.argv) > 1 else "test"
    data = Data()
    y, preds, result = score_all(data, split)
    if split == "test":
        fig_windows()
        fig_losses("default", 13)
        fig_losses("tuned", 14)
        fig_optuna()
        fig_compare(result)
        fig_horizon(result)
        fig_series(data, y, preds, split)
        fig_scatter(y, preds)
        fig_confusion(y, preds)
        fig_attention(data, split)
        fig_overfit(data, result)
