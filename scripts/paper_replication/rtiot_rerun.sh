#!/usr/bin/env bash
# rtiot_rerun.sh — regenerate the RT-IoT2022 artifacts behind Table I, from the bit-verified raw file.
# Reason: no RT-IoT result file exists on this VM or in the repo (verified by search of results/, logs/,
# ~/harvest*.tgz, git history over all 48 commits). The paper's Table I therefore had no public artifact.
# This re-runs the SAME committed pipeline on the SAME raw CSV (SHA256 checked) and writes new artifacts.
#
# Runs are per-seed end-to-end (encoder AND autoencoder trained per seed) = the strict "airtight" convention.
# Nothing is committed by this script; it only writes into results/ and a staging dir.
set -uo pipefail
cd "$HOME/dualscore-edgeproto"
VENV=.venv/bin/python
[ -x "$VENV" ] || VENV=python3
SEEDS="${SEEDS:-42 123 2025}"
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
STAGE=results/tables/rtiot_rerun_20261125
mkdir -p "$STAGE" data/raw/RT-IoT2022
LOG="$STAGE/run.log"; exec > >(tee -a "$LOG") 2>&1
echo "### rtiot_rerun started $(date -u +%FT%TZ) | python=$($VENV -V 2>&1)"

RAW=~/RT_IOT2022
WANT=956956c09c1764584fa08acd0f6876475626bcedcd6a6b1f8c492c2e9a2089ea
HAVE=$(sha256sum "$RAW" | cut -d' ' -f1)
echo "### 0. raw-file identity: want $WANT"
echo "                       have $HAVE"
if [ "$HAVE" != "$WANT" ]; then echo "ABORT: raw RT_IOT2022 does not match the recorded hash"; exit 2; fi
if [ ! -f data/raw/RT-IoT2022/RT_IOT2022.csv ]; then cp "$RAW" data/raw/RT-IoT2022/RT_IOT2022.csv; echo "### copied raw into data/raw/ (untracked, gitignored)"; fi

PROC=data/processed/rtiot2022_grouped_48.csv
if [ ! -f "$PROC" ]; then
  echo "### 1. preprocessing (prepare_rtiot2022.py, conservative_no_ports)"
  mkdir -p data/processed
  $VENV src/data/prepare_rtiot2022.py --input data/raw/RT-IoT2022/RT_IOT2022.csv \
      --output "$PROC" --feature_mode conservative_no_ports --exclude_tiny_bruteforce 1
else echo "### 1. $PROC already present -- keeping it"; fi
wc -l "$PROC"; ls -la data/processed/ | tail -5

declare -A UNK=( [rt_h1_arp_spoofing]=ARP_Spoofing [rt_h2_recon]=Recon [rt_h3_dos]=DoS )
for H in rt_h1_arp_spoofing rt_h2_recon rt_h3_dos; do
  echo "### 2. split for $H (70/10/20, random_state=42, scaler fit on train only; ONE canonical split, reused by every seed)"
  if ! $VENV src/data/make_splits.py --input "$PROC" --config "configs/$H.yaml" --output_dir data/splits \
      > "$STAGE/split_${H}.log" 2>&1; then echo "SPLIT FAIL $H"; continue; fi
  tail -4 "$STAGE/split_${H}.log"
  for S in $SEEDS; do
    P="${H}_s${S}"            # per-seed name -> per-seed split symlinks -> per-seed model, AE cache and result JSONs
    if [ ! -f "data/splits/${H}_test_unknown.csv" ]; then echo "   MISSING canonical split for $H"; continue; fi
    for f in _train.csv _val.csv _test_known.csv _test_unknown.csv _scaler.pkl; do
      [ -e "data/splits/${P}${f}" ] || ln -s "${H}${f}" "data/splits/${P}${f}"
    done
    MD=models/rt_rerun/$P
    if [ ! -f "$MD/best_edgeproto.pt" ]; then
      echo "### 3. base EdgeProto train $P seed=$S (30 epochs, early stop patience 6)"
      mkdir -p "$MD"
      timeout 3000 $VENV src/training/train_edgeproto.py --config "configs/$H.yaml" \
        --data_prefix "data/splits/$P" --output_dir "$MD" --seed "$S" >> "$STAGE/train_${P}.log" 2>&1 \
        || { echo "TRAIN FAIL $P (see train_${P}.log)"; continue; }
    else echo "### 3. base model for $P exists"; fi
    echo "### 4. hybrid eval $P (per-seed AE trained fresh; all 4 fusion rules)"
    rm -f "models/hybrid_autoencoders/${P}_ae_known.pt"   # drop the cached AE so THIS seed trains its own
    mkdir -p results/tables/hybrid results/scores/hybrid
    timeout 1800 $VENV src/evaluation/evaluate_edgeproto_hybrid.py --prefix "$P" \
      --config "configs/$H.yaml" --edgeproto_model "$MD/best_edgeproto.pt" \
      --unknown "${UNK[$H]}" > "$STAGE/eval_${P}.log" 2>&1 \
      && echo "   ok $P" || { echo "   EVAL FAIL $P"; tail -6 "$STAGE/eval_${P}.log"; }
    timeout 1200 $VENV src/evaluation/evaluate_edgeproto_extended.py --prefix "data/splits/$P" \
      --config "configs/$H.yaml" --model_path "$MD/best_edgeproto.pt" \
      --experiment "${P}_base" --output_json "$STAGE/base_${P}.json" \
      --output_npz "$STAGE/base_${P}.npz" > "$STAGE/base_${P}.log" 2>&1 \
      && echo "   base ok $P" || { echo "   BASE FAIL $P"; tail -4 "$STAGE/base_${P}.log"; }
  done
done

echo "### 5. summary: mean +/- population std over seeds, base and hybrid"
$VENV - "$STAGE" <<'PY'
import json, glob, os, sys, statistics as st
from collections import defaultdict
stage = sys.argv[1]
paper_base = {'rt_h1_arp_spoofing': 0.9855, 'rt_h2_recon': 0.9842, 'rt_h3_dos': 0.9113}
paper_hyb  = {'rt_h1_arp_spoofing': 0.9925, 'rt_h2_recon': 0.9850, 'rt_h3_dos': 0.9972}
acc = defaultdict(lambda: defaultdict(list))
for f in glob.glob('results/tables/hybrid/rt_h*_results.json'):
    d = json.load(open(f))
    pre = d['prefix'].rsplit('_s', 1)[0]
    acc[pre][d['model']].append((d['AUROC'], d['OSCR']))
rows = []
for pre in sorted(acc):
    for rule in ['Hybrid-Mean-50-50', 'Hybrid-Max', 'Hybrid-AE-0.75', 'Hybrid-Proto-0.75']:
        v = acc[pre].get(rule) or []
        if not v: continue
        au = [x[0] for x in v]; osc = [x[1] for x in v]
        rows.append((pre, rule, len(v), st.mean(au), st.pstdev(au) if len(au) > 1 else 0.0,
                     st.mean(osc), "/".join(f"{a:.4f}" for a in au)))
out = os.path.join(stage, 'rtiot_summary.csv')
with open(out, 'w') as fh:
    fh.write("holdout,rule,n_seeds,AUROC_mean,AUROC_std_pop,OSCR_mean,per_seed_AUROC,paper_hybrid_AUROC,paper_base_AUROC\n")
    for r in rows:
        hb = paper_hyb.get(r[0]); pb = paper_base.get(r[0])
        fh.write("%s,%s,%d,%.4f,%.4f,%.4f,%s,%s,%s\n" % (r[0], r[1], r[2], r[3], r[4], r[5], r[6],
                hb if hb else '', pb if pb else ''))
        if r[1] == 'Hybrid-Mean-50-50':
            d = ('%+.4f' % (r[3]-hb)) if hb is not None else 'n/a'
            print("  %-22s %s  mean=%.4f popstd=%.4f  per-seed=%s | paper hybrid %s (diff %s)"
                  % (r[0], r[1], r[3], r[4], r[6], hb, d))
print("  wrote", out)
print("  NOTE: this is a REPLICATION of Table I on the same raw data and same committed pipeline,")
print("  retrained end-to-end per seed. Deltas vs the Aug numbers reflect retraining, not a change")
print("  in method. The paper should quote whichever run it publishes artifacts for.")
PY
echo "### done $(date -u +%FT%TZ). PASTE BACK: the '### 5' block and any FAIL lines."
grep -c "FAIL" "$STAGE/run.log" | sed 's/^/### total FAIL lines: /'
