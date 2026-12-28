#!/usr/bin/env bash
# Tüm deneyler sırayla; bağımsız parçalar ikişer ikişer. Yarıda kalırsa tekrar çalıştırmak yeterli.
set -e
cd "$(dirname "$0")"; export PYTHONIOENCODING=utf-8; mkdir -p results/logs
PY=.venv/Scripts/python.exe
both() { $PY $1 > "results/logs/$3_a.log" 2>&1 & a=$!; $PY $2 > "results/logs/$3_b.log" 2>&1 & b=$!; wait $a; wait $b; }
both "train.py windows 168" "train.py windows 24 48 72" windows
$PY train.py windows
both "train.py default CNN CNN-BiLSTM-Attention" "train.py default BiLSTM CNN-BiLSTM" default
both "tune.py CNN-BiLSTM-Attention" "tune.py CNN BiLSTM CNN-BiLSTM" tune
both "train.py tuned CNN CNN-BiLSTM-Attention" "train.py tuned BiLSTM CNN-BiLSTM" tuned
echo BITTI
