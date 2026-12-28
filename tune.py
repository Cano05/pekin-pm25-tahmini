"""Optuna ile hiperparametre arama. Çalıştır: python tune.py [model adı ...]

Seçim yalnızca doğrulama hatasına göre yapılır, test verisi kullanılmaz.
Her denemenin puanı 3 tohumun ortalamasıdır. Tek tohumla yapılan ilk turda (results/optuna_ilk_tur)
Optuna iyi ayarı değil şanslı başlangıcı seçmişti: kazanç diğer tohumlarda kayboluyordu.
Yarıda kesilirse aynı komutla kaldığı yerden devam eder.
"""
import json
import sys

import optuna

from data import Data
from train import DEFAULTS, MODELS, OURS, RESULTS, SEEDS, chosen_window, fit


def space(trial, name):
    cfg = dict(DEFAULTS)
    if name != "BiLSTM":
        cfg["filters"] = trial.suggest_categorical("filters", [32, 64, 128])
        cfg["kernel"] = trial.suggest_categorical("kernel", [3, 5, 7])
    cfg["hidden"] = trial.suggest_categorical("hidden", [32, 64, 128])
    cfg["dropout"] = trial.suggest_float("dropout", 0.0, 0.6)
    cfg["lr"] = trial.suggest_float("lr", 1e-4, 2e-3, log=True)
    cfg["batch"] = trial.suggest_categorical("batch", [256, 512, 1024])
    cfg["weight_decay"] = trial.suggest_float("weight_decay", 1e-6, 1e-1, log=True)
    return cfg


def tune(name, data, window):
    n_trials = 30 if name == OURS else 20
    study = optuna.create_study(
        study_name=name, storage=f"sqlite:///{(RESULTS / f'optuna_{name}.db').as_posix()}",
        load_if_exists=True, direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=0, n_startup_trials=8),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=8, n_warmup_steps=0))
    if not study.trials:  # ilk deneme varsayılan ayarlar olsun ki kazanç ölçülebilsin
        first = {k: v for k, v in DEFAULTS.items() if name != "BiLSTM" or k not in ("filters", "kernel")}
        study.enqueue_trial(first)

    def objective(trial):
        cfg, scores = space(trial, name), []
        for step, seed in enumerate(SEEDS):
            _, info = fit(name, data, cfg, seed=seed, window=window)
            scores.append(info["val_rmse"])
            trial.report(sum(scores) / len(scores), step)
            if step < len(SEEDS) - 1 and trial.should_prune():
                raise optuna.TrialPruned()
        trial.set_user_attr("tohumlar", scores)
        return sum(scores) / len(scores)

    finished = (optuna.trial.TrialState.COMPLETE, optuna.trial.TrialState.PRUNED)
    left = n_trials - len(study.get_trials(states=finished))
    if left > 0:
        study.optimize(objective, n_trials=left)

    trials = study.get_trials(states=finished)
    study.trials_dataframe().to_csv(RESULTS / f"optuna_{name}.csv", index=False)
    out = dict(best={**DEFAULTS, **study.best_params}, best_trial=study.best_trial.number,
               best_val_rmse=study.best_value,
               default_val_rmse=study.trials[0].value,
               deneme=len(trials), budanan=sum(t.state.name == "PRUNED" for t in trials),
               onem=optuna.importance.get_param_importances(study))
    (RESULTS / f"optuna_{name}.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(name, json.dumps(out, indent=1), flush=True)


if __name__ == "__main__":
    data = Data()
    for model_name in sys.argv[1:] or MODELS:
        tune(model_name, data, chosen_window())
