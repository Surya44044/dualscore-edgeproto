#!/usr/bin/env python3
"""Seed wrapper for the pseudo-open trainer.

train_edgeproto_pseudoopen.py exposes train(config_path, data_prefix, output_dir) and accepts no
--seed argument: it imports `random` but never seeds it, so every invocation draws from the global
RNG and is not reproducible. That is why the original pseudo-open figures were a single unseeded
run. This wrapper sets the three RNGs and then calls the project's own train() UNMODIFIED, so the
3 "seeds" reported for the pseudo-open variant are produced by the same code path as the paper.
"""
import argparse, os, random, sys
sys.path.insert(0, os.getcwd())

ap = argparse.ArgumentParser()
ap.add_argument('--seed', type=int, required=True)
ap.add_argument('--config', required=True)
ap.add_argument('--data_prefix', required=True)
ap.add_argument('--output_dir', required=True)
a = ap.parse_args()

import numpy as np, torch
random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
torch.use_deterministic_algorithms(False)

from src.training.train_edgeproto_pseudoopen import train
os.makedirs(a.output_dir, exist_ok=True)
print('PO seeded run: seed=%d config=%s prefix=%s' % (a.seed, a.config, a.data_prefix), flush=True)
train(a.config, a.data_prefix, a.output_dir)
p = os.path.join(a.output_dir, 'best_edgeproto_pseudoopen.pt')
os.replace(p, os.path.join(a.output_dir, 'best_edgeproto_pseudoopen_s%d.pt' % a.seed))
print('saved', os.path.join(a.output_dir, 'best_edgeproto_pseudoopen_s%d.pt' % a.seed), flush=True)
