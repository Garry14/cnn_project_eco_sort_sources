#!/usr/bin/env bash
# Percobaan perbaikan presisi kelas `residu`. Dipilih dari VALIDASI saja (--skip-test).
# Pakai: bash run_experiments.sh  (dari folder ini)
PY=../../.venv-train/Scripts/python.exe
DATA=../../data/raw/dataset-resized
OUT=../../artifacts/exp
run() {
  tag="$1"; shift
  mkdir -p "$OUT/$tag"
  echo "=== $tag: $*"
  "$PY" -u 02_train.py --data "$DATA" --out "$OUT/$tag" --skip-test "$@" > "$OUT/$tag/log.txt" 2>&1
  grep "^VAL" "$OUT/$tag/log.txt"
}
run A_base
run B_cw05          --cw-power 0.5
run C_cw0           --cw-power 0
run D_uf5_cw05_e20  --unfreeze-from 5 --ft-epochs 20 --cw-power 0.5
run E_uf5_cw1_e20   --unfreeze-from 5 --ft-epochs 20
run F_ls0_uf7_cw05  --label-smoothing 0 --unfreeze-from 7 --ft-epochs 20 --cw-power 0.5
echo "SELESAI"
