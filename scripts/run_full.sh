#!/usr/bin/env bash
# Full baseline experiments (meant for a large GPU; run after scripts/setup_remote.sh).
#   bash scripts/run_full.sh                 # everything
#   STAGES="table1 eval" bash scripts/run_full.sh
#   PAIRS="rock pika" bash scripts/run_full.sh
# Long: run inside tmux/screen or with nohup. Results go to outputs/, logs to outputs/_logs/.
set -euo pipefail
cd "$(dirname "$0")/.."
# shellcheck disable=SC1091
[ -f .venv/bin/activate ] && . .venv/bin/activate

PREC=${PRECISION:-fp32}            # fp32 = numerically like the original code
STAGES=${STAGES:-"table1 table1_fixed author eval"}
# the 19 pairs recoverable from the paper figures (others have no input images)
PAIRS=${PAIRS:-"rock noface scar rick_morty wc pika arya bird alien gpt pentagon scream armstrong danny phoenix gandalf anakin godzilla thanos"}
CFGS=$(for p in $PAIRS; do echo configs/$p.yaml; done)
mkdir -p outputs/_logs

for st in $STAGES; do
  echo "=== stage $st  ($(date))"
  case $st in
    table1)        # Table 1 / Fig. 5: 5 schemes, 17 frames, 200 DDIM steps, steps 60-110, eta .1
      python scripts/run.py $CFGS --method table1 --precision "$PREC" 2>&1 | tee outputs/_logs/table1.log ;;
    table1_fixed)  # the paper's method with the code/paper discrepancies fixed
      python scripts/run.py $CFGS --method ours --fix all --tag ours+fixed --set num_frames=17 ddim_steps=200 \
        min_steps=0.3 max_steps=0.55 ddim_eta=0.1 --precision "$PREC" 2>&1 | tee outputs/_logs/table1_fixed.log ;;
    author)        # each pair with the author's own per-pair settings (17 or 65 frames)
      python scripts/run.py $CFGS --method ours --tag author --precision "$PREC" 2>&1 | tee outputs/_logs/author.log ;;
    eval)
      python scripts/evaluate.py outputs --methods naive interp_denoise did did_noshare ours ours+fixed \
        2>&1 | tee outputs/_logs/eval.txt
      for p in $PAIRS; do [ -d outputs/$p ] && python scripts/make_strip.py outputs/$p --compare; done ;;
    *) echo "unknown stage $st"; exit 1 ;;
  esac
done
echo "=== all done ($(date)); summary in outputs/_logs/eval.txt"
