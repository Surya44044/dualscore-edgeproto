#!/usr/bin/env python3
"""Compute the BASE (prototype-only) zero-day AUROC for the RT-IoT replication, from the
per-seed EdgeProto checkpoints written by train_edgeproto.py. Two conventions reported:
  raw  : AUROC against min_j ||z-c_j||^2           (no normalisation)
  zval : AUROC against the same score z-normalised on validation-known  (matches the
          Proto-weighted fusion convention used for the hybrid)
Also emits per-seed values so std is never hidden. Writes results/tables/rtiot_rerun_20261125/base_scores.csv
"""
import json, os, sys, glob
import numpy as np, torch, yaml
from sklearn.metrics import roc_auc_score
sys.path.insert(0, os.getcwd())
from src.data.feature_mapping import get_dataloaders
from src.models.edgeproto import get_model

def load_cfg(p):
    d = yaml.safe_load(open(p))
    inc = d.pop('include', None)
    if inc:
        base = yaml.safe_load(open(os.path.join(os.path.dirname(p), inc)))
        for k, v in base.items():
            if isinstance(v, dict):
                d.setdefault(k, {})
                for kk, vv in v.items(): d[k].setdefault(kk, vv)
            else: d.setdefault(k, v)
    return d

rows = []
for ckpt in sorted(glob.glob('models/rt_rerun/*/best_edgeproto.pt')):
    pre = os.path.basename(os.path.dirname(ckpt))
    hold = pre.rsplit('_s', 1)[0]
    cfg = load_cfg(f'configs/{hold}.yaml')
    dp = f'data/splits/{pre}'
    tr, va, tk, tu, lm = get_dataloaders(dp+'_train.csv', dp+'_val.csv',
                                         dp+'_test_known.csv', dp+'_test_unknown.csv', batch_size=256)
    dev = torch.device('cpu')
    m = get_model(cfg, num_classes=len(lm)).to(dev)
    m.load_state_dict(torch.load(ckpt, map_location=dev)); m.eval()
    emb, lab = [], []
    with torch.no_grad():
        for x, y in tr:
            emb.append(m.encoder(x.to(dev))); lab.append(y)
    protos = m.compute_prototypes(torch.cat(emb), torch.cat(lab), len(lm))
    def dmin(loader):
        out = []
        with torch.no_grad():
            for x, _y in loader:
                _, d = m(x.to(dev), prototypes=protos)
                out.append(d.min(1).values.cpu().numpy() if hasattr(d, 'min') else d)
        a = np.concatenate(out)
        return a if a.ndim == 1 else a.min(1)
    Dv, Dk, Du = dmin(va), dmin(tk), dmin(tu)
    y = np.r_[np.zeros(len(Dk)), np.ones(len(Du))]
    raw = roc_auc_score(y, np.r_[Dk, Du])
    mu, sd = Dv.mean(), Dv.std() + 1e-8
    z = roc_auc_score(y, np.r_[(Dk-mu)/sd, (Du-mu)/sd])
    rows.append(dict(prefix=pre, holdout=hold, raw=raw, zval=z,
                     n_known=len(Dk), n_unknown=len(Du)))
    print('%-34s raw %.4f  zval %.4f  (n %d/%d)' % (pre, raw, z, len(Dk), len(Du)), flush=True)

import statistics as st
out = 'results/tables/rtiot_rerun_20261125/base_scores.csv'
os.makedirs(os.path.dirname(out), exist_ok=True)
byp = {}
for r in rows: byp.setdefault(r['holdout'], []).append(r)
with open(out, 'w') as f:
    f.write('holdout,convention,n_seeds,AUROC_mean,AUROC_std_pop,per_seed,n_known_test,n_unknown_test\n')
    for h, rs in sorted(byp.items()):
        for c in ('raw', 'zval'):
            v = [x[c] for x in rs]
            f.write('%s,%s,%d,%.4f,%.4f,%s,%d,%d\n' % (
                h, c, len(v), st.mean(v), st.pstdev(v) if len(v) > 1 else 0.0,
                '/'.join('%.4f' % x for x in v), rs[0]['n_known'], rs[0]['n_unknown']))
            print('SUMMARY %-22s %-4s mean %.4f popstd %.4f per-seed %s' % (
                h, c, st.mean(v), st.pstdev(v) if len(v) > 1 else 0.0, '/'.join('%.4f' % x for x in v)), flush=True)
json.dump(rows, open(out.replace('.csv', '.json'), 'w'), indent=1)
print('wrote', out)
