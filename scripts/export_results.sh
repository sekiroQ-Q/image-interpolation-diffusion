#!/usr/bin/env bash
# Rebuild results/ (tables + logs, no images) from outputs/ after run_full.sh.
#   bash scripts/export_results.sh                       # overwrites ./results
#   RESULTS_DIR=/tmp/results bash scripts/export_results.sh
set -euo pipefail
cd "$(dirname "$0")/.."
# shellcheck disable=SC1091
[ -f .venv/bin/activate ] && . .venv/bin/activate
RES=${RESULTS_DIR:-results}
mkdir -p "$RES/table1" "$RES/author" "$RES/inversion"

python scripts/evaluate.py outputs --methods naive interp_denoise did did_noshare ours ours+fixed \
  --csv-dir "$RES/table1" 2>/dev/null > "$RES/table1/eval.txt"
python scripts/evaluate.py outputs --methods author --csv-dir "$RES/author" 2>/dev/null > "$RES/author/eval.txt"
# improvements 1-2: DDIM inversion, + attention interpolation (Table 1 setup, same TI as ours+fixed)
python scripts/evaluate.py outputs --methods naive ours ours+fixed inv inv_g3 inv_attn inv_attn_m08 \
  --csv-dir "$RES/inversion" 2>/dev/null > "$RES/inversion/eval.txt"

echo "pair,method,minutes,precision" > "$RES/run_times.csv"
for f in outputs/*/*/run.yaml; do
  IFS=/ read -r _ pair method _ <<< "$f"
  case $method in *_quick) continue ;; esac   # smoke tests
  echo "$pair,$method,$(awk '/^minutes:/{print $2}' "$f"),$(awk '/^precision:/{print $2}' "$f")" >> "$RES/run_times.csv"
done

# logs, with the home directory replaced by ~
copy_log() { [ -f "$1" ] && sed "s#$(cd ~ && pwd -P)#~#g; s#$HOME#~#g" "$1" > "$2" || echo "[skip] no $1"; }
copy_log outputs/_logs/table1.log "$RES/table1/run.log"
copy_log outputs/_logs/table1_fixed.log "$RES/table1/run_fixed.log"
copy_log outputs/_logs/author.log "$RES/author/run.log"
copy_log outputs/_logs/inv.log "$RES/inversion/run_inv.log"
copy_log outputs/_logs/inv_g3.log "$RES/inversion/run_inv_g3.log"
copy_log outputs/_logs/inv_attn.log "$RES/inversion/run_inv_attn.log"
copy_log outputs/_logs/inv_attn_m08.log "$RES/inversion/run_inv_attn_m08.log"

python scripts/make_results_md.py "$RES"
