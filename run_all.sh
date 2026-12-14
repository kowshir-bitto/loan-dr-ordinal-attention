#!/usr/bin/env bash
# Full pipeline: preprocess -> train every experiment -> XAI -> tables and figures.
# Finished runs (log.json exists) are skipped, so the script can be restarted safely.
set -e
cd "$(dirname "$0")"
JOBS=${JOBS:-3}
MODELS="loan_dr resnet50 densenet121 efficientnet_b0 mobilenetv3 convnext_tiny vit_small"
mkdir -p runs/logs

[ -f data/meta.csv ] || python3 prep.py

{
  for m in $MODELS loan_dr_noms loan_dr_noattn loan_dr_noord; do echo "$m t2 enh $m"; done
  echo "loan_dr t2 raw loan_dr_raw"
  for t in t3 t1; do for m in $MODELS; do echo "$m $t enh $m"; done; done
} | while read -r m t img tag; do
  [ -f "runs/$t/$tag/log.json" ] || echo "$m $t $img $tag"
done | xargs -P "$JOBS" -L 1 bash -c \
  'python3 train.py --model $0 --task $1 --img $2 --tag $3 > runs/logs/$1_$3.log 2>&1 || echo "FAILED $1 $3"'

python3 xai.py --task t2
python3 analysis.py
