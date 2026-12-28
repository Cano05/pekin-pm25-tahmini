"""Ortak eğitim döngüsü ve deneyler.

python train.py smoke      uçtan uca hızlı kontrol (ezberleme testi + epoch süresi)
python train.py windows    pencere boyutu deneyi (yalnızca doğrulama verisi)
python train.py default    4 model, varsayılan ayarlar, 3 tohum
python train.py tuned      4 model, Optuna'nın bulduğu ayarlar, 3 tohum

Deneyler parçalı çalışabilir: "windows 168" ya da "default CNN BiLSTM" yalnızca o parçaları eğitir.
Biten koşular tekrarlanmaz; en sonda parçasız "windows" özeti yazar.
"""
import json
import sys
import time
from pathlib import Path

import torch
from torch import nn

from data import Data
from models.bilstm import BiLSTM
from models.cnn import CNN
from models.cnn_bilstm import CNNBiLSTM
from models.cnn_bilstm_attention import CNNBiLSTMAttention

MODELS = {"CNN": CNN, "BiLSTM": BiLSTM, "CNN-BiLSTM": CNNBiLSTM, "CNN-BiLSTM-Attention": CNNBiLSTMAttention}
OURS = "CNN-BiLSTM-Attention"
DEFAULTS = dict(filters=64, kernel=3, hidden=64, dropout=0.3, lr=3e-4, batch=512, weight_decay=1e-3)
SEEDS = (0, 1, 2)
WINDOWS = (24, 48, 72, 168)
# Ardışık saatlerin pencereleri neredeyse aynıdır. Tüm pencerelerle tek epoch bile aşırı öğretiyordu;
# her epoch'ta yeni rastgele bir örneklem kullanmak loss eğrisini ayrıntılı hâle getirir.
EPOCH_SAMPLES = 24_000
VAL_STRIDE = 3
RESULTS = Path(__file__).parent / "results"
RUNS = RESULTS / "runs"


def build(name, n_features, cfg):
    keys = ["hidden", "dropout"] if name == "BiLSTM" else ["filters", "kernel", "hidden", "dropout"]
    return MODELS[name](n_features, **{k: cfg[k] for k in keys})


@torch.no_grad()
def mse(model, data, origins, window):
    """Dropout kapalıyken ortalama kare hata (ölçekli birimde)."""
    model.eval()
    total = 0.0
    for part in origins.split(1024):
        x, y = data.batch(part, window)
        total += nn.functional.mse_loss(model(x), y).item() * len(part)
    return total / len(origins)


def fit(name, data, cfg, seed=0, window=72, epochs=60, patience=10, on_epoch=None):
    """Eğitir; doğrulama hatası `patience` epoch iyileşmezse durur ve en iyi ağırlığı geri yükler."""
    torch.manual_seed(seed)
    model = build(name, len(data.features), cfg).to(data.device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=4)
    train, val = data.origins["train"], data.origins["val"][::VAL_STRIDE]
    # Eğitim hatası da dropout kapalı ölçülür ki doğrulama ile adil kıyaslansın.
    probe = train[torch.linspace(0, len(train) - 1, min(20_000, len(train)), device=data.device).long()]
    history, best, best_state, wait, start = [], float("inf"), None, 0, time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        for idx in torch.randperm(len(train), device=data.device)[:EPOCH_SAMPLES].split(cfg["batch"]):
            x, y = data.batch(train[idx], window)
            loss = nn.functional.mse_loss(model(x), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        row = dict(epoch=epoch, train=mse(model, data, probe, window), val=mse(model, data, val, window),
                   lr=opt.param_groups[0]["lr"])
        history.append(row)
        sched.step(row["val"])
        if row["val"] < best:
            best, wait = row["val"], 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
        if on_epoch:
            on_epoch(epoch, best)
        if wait >= patience:
            break
    model.load_state_dict(best_state)
    info = dict(model=name, seed=seed, window=window, cfg=cfg, history=history, best_val_mse=best,
                best_epoch=min(history, key=lambda r: r["val"])["epoch"],
                val_rmse=best ** 0.5 * data.y_std, seconds=round(time.time() - start, 1),
                params=sum(p.numel() for p in model.parameters()))
    return model, info


def run(tag, name, data, cfg, **kw):
    """Tek koşu; sonucu zaten varsa atlar, böylece yarıda kalan deney devam edebilir."""
    path = RUNS / f"{tag}.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    model, info = fit(name, data, cfg, **kw)
    RUNS.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), RUNS / f"{tag}.pt")
    path.write_text(json.dumps(info, indent=1), encoding="utf-8")
    print(f"{tag:40s} val RMSE {info['val_rmse']:.2f}  epoch {len(info['history']):2d} "
          f"(en iyi {info['best_epoch']})  {info['seconds']:.0f}s", flush=True)
    return info


def chosen_window():
    return json.loads((RESULTS / "window.json").read_text(encoding="utf-8"))["secilen"]


def smoke(data):
    for name in MODELS:
        torch.manual_seed(0)
        model = build(name, len(data.features), {**DEFAULTS, "dropout": 0.0}).to(data.device)
        opt = torch.optim.Adam(model.parameters(), 3e-3)
        x, y = data.batch(data.origins["train"][::3000], 72)
        for step in range(400):
            loss = nn.functional.mse_loss(model(x), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            first = loss.item() if step == 0 else first
        assert loss.item() < first * 0.1, f"{name} küçük parçayı ezberleyemedi"
        _, info = fit(name, data, DEFAULTS, epochs=1)
        print(f"{name:22s} ezber {first:.3f} -> {loss.item():.4f} | {info['params']:7d} parametre | "
              f"1 epoch {info['seconds']}s, val RMSE {info['val_rmse']:.1f}", flush=True)


def windows(data):
    """Tüm boylar aynı tahmin anlarında eğitilir ve ölçülür (data.MAX_WINDOW)."""
    table = {w: [run(f"window{w}_s{s}", OURS, data, DEFAULTS, seed=s, window=w)["val_rmse"] for s in SEEDS]
             for w in WINDOWS}
    mean = {w: sum(v) / len(v) for w, v in table.items()}
    best = min(mean, key=mean.get)
    spread = max(table[best]) - min(table[best])
    # Fark tohum oynaklığı içindeyse daha kısa (ucuz) pencere seçilir.
    pick = min(w for w in WINDOWS if mean[w] <= mean[best] + spread)
    out = dict(rmse=table, ortalama=mean, en_dusuk=best, tohum_oynakligi=spread, secilen=pick)
    (RESULTS / "window.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    mode, parts = sys.argv[1], sys.argv[2:]
    data = Data()
    if mode == "smoke":
        smoke(data)
    elif mode == "windows" and parts:
        for w in map(int, parts):
            for s in SEEDS:
                run(f"window{w}_s{s}", OURS, data, DEFAULTS, seed=s, window=w)
    elif mode == "windows":
        windows(data)
    elif mode in ("default", "tuned"):
        w = chosen_window()
        for name in parts or MODELS:
            cfg = DEFAULTS
            if mode == "tuned":
                cfg = json.loads((RESULTS / f"optuna_{name}.json").read_text(encoding="utf-8"))["best"]
            for s in SEEDS:
                run(f"{mode}_{name}_s{s}", name, data, cfg, seed=s, window=w)
    else:
        sys.exit(__doc__)
