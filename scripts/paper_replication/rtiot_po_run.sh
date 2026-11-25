#!/usr/bin/env bash
# rtiot_po_run.sh — replication of the pseudo-open variant reported for RT-IoT ("degraded H1/H3, rejected").
# Same raw data, same splits, same seeds; only the training objective changes (train_edgeproto_pseudoopen.py).
set -uo pipefail
cd "$HOME/dualscore-edgeproto"
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
VENV=.venv/bin/python; [ -x "$VENV" ] || VENV=python3
mkdir -p results/tables/rtiot_rerun_20261125
$VENV rtiot_oscr_audit.py > results/tables/rtiot_rerun_20261125/oscr_audit.out 2>&1 && echo "OSCR audit ok" || echo "OSCR AUDIT FAILED"
SEEDS="${SEEDS:-42 123 2025}"
STAGE=results/tables/rtiot_rerun_20261125
mkdir -p "$STAGE"
LOG="$STAGE/po_run.log"; exec > >(tee -a "$LOG") 2>&1
echo "### PO run started $(date -u +%FT%TZ)"
for H in rt_h1_arp_spoofing rt_h2_recon rt_h3_dos; do
  for S in $SEEDS; do
    P="${H}_s${S}"; MD="models/rt_rerun_po/$P"
    if [ ! -f "$MD/best_edgeproto_pseudoopen_s${S}.pt" ]; then
      mkdir -p "$MD"
      echo "### train PO $P"
      timeout 3000 $VENV rtiot_po_seeded.py --config "configs/$H.yaml" \
        --data_prefix "data/splits/$P" --output_dir "$MD" --seed "$S" > "$STAGE/po_train_${P}.log" 2>&1 \
        || { echo "PO TRAIN FAIL $P"; tail -3 "$STAGE/po_train_${P}.log"; continue; }
    else echo "### PO model for $P exists"; fi
    [ -f "data/splits/${P}_train.csv" ] || for f in _train.csv _val.csv _test_known.csv _test_unknown.csv _scaler.pkl; do ln -s "${H}${f}" "data/splits/${P}${f}"; done
    echo "### eval PO $P"
    timeout 900 $VENV src/evaluation/evaluate_edgeproto_extended.py --prefix "data/splits/$P" \
      --config "configs/$H.yaml" --model_path "$MD/best_edgeproto_pseudoopen_s${S}.pt" --po \
      --experiment "${P}_po" --output_json "$STAGE/po_${P}.json" --output_npz "$STAGE/po_${P}.npz" \
      > "$STAGE/po_eval_${P}.log" 2>&1 && echo "   ok $P" || { echo "PO EVAL FAIL $P"; tail -4 "$STAGE/po_eval_${P}.log"; }
  done
done
echo "### PO aggregate"
$VENV - <<'PY'
import json, glob, os, statistics as st
from collections import defaultdict
STAGE='results/tables/rtiot_rerun_20261125'
g=defaultdict(list)
for f in sorted(glob.glob(STAGE+'/po_rt_h*_s*.json')):
    d=json.load(open(f)); pre=d.get('experiment') or os.path.basename(f)
    pre=pre.replace('_po','')
    h=pre.rsplit('_s',1)[0].replace('rt_','').split('_s')[0]
    g[pre.rsplit('_s',1)[0]].append((pre, d.get('AUROC'), d.get('OSCR')))
out=open(STAGE+'/po_summary.csv','w'); out.write('holdout,n_seeds,AUROC_mean,AUROC_std_pop,per_seed,OSCR_mean\n')
for h in sorted(g):
    au=[x[1] for x in g[h] if x[1] is not None]; oc=[x[2] for x in g[h] if x[2] is not None]
    if not au: continue
    out.write('%s,%d,%.4f,%.4f,%s,%s\n'%(h,len(au),st.mean(au),st.pstdev(au) if len(au)>1 else 0.0,
            '/'.join('%.4f'%a for a in au), '%.4f'%st.mean(oc) if oc else ''))
    print('PO %-22s n=%d AUROC %.4f +- %.4f  per-seed %s'%(h,len(au),st.mean(au),
            st.pstdev(au) if len(au)>1 else 0.0, '/'.join('%.4f'%a for a in au)), flush=True)
out.close(); print('wrote', STAGE+'/po_summary.csv')
PY
echo "### PO done $(date -u +%FT%TZ)"
