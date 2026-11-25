#!/usr/bin/env python3
"""Scoped re-run of the repo's OWN hybrid-metric audit for the RT-IoT replication prefixes.

Why this exists: evaluate_edgeproto_hybrid.py computes `oscr_val` ONCE, outside the
`for rule_name` loop, from the base model's softmax confidence, and then writes that same
number into all four fusion-rule JSONs. `src/evaluation/audit_hybrid_metrics.py` was written to
repair exactly that (its own header says so). We reuse its functions -- compute_oscr,
ensure_unknown_score_direction, get_edgeproto_correctness -- instead of reimplementing them, but
scoped to the RT replication prefixes so that no other artifact is modified (that script overwrites
JSONs in place, which would touch the published CICIoT files).
"""
import os, sys, glob, json, csv
import numpy as np, torch
sys.path.insert(0, os.getcwd())
from src.evaluation.oscr import compute_oscr
from src.evaluation.open_set_metrics_extended import (binary_open_set_metrics,
                                                      ensure_unknown_score_direction)
from src.evaluation.audit_hybrid_metrics import get_edgeproto_correctness

STAGE = 'results/tables/rtiot_rerun_20261125'
RULES = ['Hybrid-Mean-50-50', 'Hybrid-Max', 'Hybrid-AE-0.75', 'Hybrid-Proto-0.75']
os.makedirs(STAGE, exist_ok=True)

def stage_prefix(pre):
    """get_edgeproto_correctness() hardcodes models/<pre>/ and configs/<pre>.yaml, so provide them."""
    os.makedirs('models/%s' % pre, exist_ok=True)
    src_model = 'models/rt_rerun/%s/best_edgeproto.pt' % pre
    dst = 'models/%s/best_edgeproto.pt' % pre
    if os.path.exists(src_model) and not os.path.exists(dst):
        os.symlink(os.path.abspath(src_model), dst)
    hold = pre.rsplit('_s', 1)[0]
    cfg = 'configs/%s.yaml' % pre
    if not os.path.exists(cfg):
        open(cfg, 'w').write(open('configs/%s.yaml' % hold).read())
    return os.path.exists(dst)

rows = []
cache = {}
for jf in sorted(glob.glob('results/tables/hybrid/rt_h*_s*_results.json')):
    d = json.load(open(jf))
    pre, rule = d['prefix'], d['model']
    npz = 'results/scores/hybrid/%s_%s_scores.npz' % (pre, rule)
    if not os.path.exists(npz):
        print('skip (no npz):', pre, rule); continue
    if pre not in cache:
        if not stage_prefix(pre):
            print('skip (no model):', pre); continue
        print('correctness for', pre, flush=True)
        cache[pre] = get_edgeproto_correctness(pre)
    z = np.load(npz)
    sk, su = z['score_k'], z['score_u']
    ka, ua, inv = ensure_unknown_score_direction(sk, su, score_name='%s_%s' % (pre, rule))
    ka = np.asarray(ka, dtype=np.float64); ua = np.asarray(ua, dtype=np.float64)
    y_true = np.concatenate([np.zeros(len(sk)), np.ones(len(su))])
    ext = binary_open_set_metrics(y_true, np.concatenate([sk, su]))
    oscr_mirror = float(compute_oscr(-sk, -su, cache[pre]))       # exactly what the repo tool does
    oscr_adj = float(compute_oscr(-ka, -ua, cache[pre]))          # direction-corrected variant
    rows.append(dict(prefix=pre, holdout=pre.rsplit('_s', 1)[0], seed=pre.rsplit('_s', 1)[1],
                     rule=rule, AUROC=ext['AUROC'], OSCR=oscr_mirror, OSCR_diradj=oscr_adj,
                     inverted=int(bool(inv)), n_known=len(sk), n_unknown=len(su)))
    print('  %-26s %-18s AUROC %.4f OSCR %.4f (adj %.4f, inv %d)'
          % (pre, rule, ext['AUROC'], oscr_mirror, oscr_adj, inv), flush=True)

out = os.path.join(STAGE, 'oscr_audited.csv')
with open(out, 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader(); [w.writerow(r) for r in rows]
print('wrote', out, 'rows', len(rows))

import statistics as st
from collections import defaultdict
g = defaultdict(lambda: defaultdict(list))
for r in rows:
    g[r['holdout']][r['rule']].append(r)
so = os.path.join(STAGE, 'oscr_audited_summary.csv')
with open(so, 'w', newline='') as f:
    f.write('holdout,rule,n_seeds,AUROC_mean,AUROC_std_pop,OSCR_mean,OSCR_std_pop,'
            'OSCR_diradj_mean,inverted_any,per_seed_OSCR\n')
    for h in sorted(g):
        for ru in RULES:
            v = g[h].get(ru) or []
            if not v: continue
            au = [x['AUROC'] for x in v]; os_ = [x['OSCR'] for x in v]; oa = [x['OSCR_diradj'] for x in v]
            f.write('%s,%s,%d,%.4f,%.4f,%.4f,%.4f,%.4f,%d,%s\n' % (
                h, ru, len(v), st.mean(au), st.pstdev(au) if len(au) > 1 else 0.0,
                st.mean(os_), st.pstdev(os_) if len(os_) > 1 else 0.0, st.mean(oa),
                int(any(x['inverted'] for x in v)), '/'.join('%.4f' % x for x in os_)))
            if ru == 'Hybrid-Mean-50-50':
                print('AUDITED %-20s mean AUROC %.4f  OSCR %.4f (dir-adj %.4f)'
                      % (h, st.mean(au), st.mean(os_), st.mean(oa)), flush=True)
print('wrote', so)
