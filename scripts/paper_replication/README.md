# Replication drivers used for the 2026-11-25 paper audit

These are the exact entry points used to produce and verify the artifacts in
`docs/ciciot2023_results/`. They are thin drivers around the committed pipeline; none of them
alters a published number by hand.

| script | what it does |
|---|---|
| `verify_and_publish.sh` | locates the calibration CSVs, recomputes mean / population std / per-seed values from them, cross-checks the CICIoT tables from the per-seed hybrid JSONs, measures real checkpoint sizes, stages artifacts into `docs/`. Read-only unless `COMMIT=1` (and `PUSH=1`) is set. |
| `rtiot_rerun.sh` | regenerates the RT-IoT2022 table from the raw CSV: hash-checks it, preprocesses, builds one canonical split, trains encoder + per-seed autoencoder for seeds 42/123/2025, evaluates all four fusion rules, writes per-seed JSONs + an aggregation CSV. |
| `base_score_rtiot.py` | independent re-scoring of the base (prototype-only) model from the saved checkpoints; cross-checks `evaluate_edgeproto_extended.py` output digit for digit. |
| `rtiot_oscr_audit.py` | recomputes OSCR on the FUSED score with closed-set correctness, reusing `audit_hybrid_metrics.get_edgeproto_correctness` and `compute_oscr`, scoped to the RT prefixes (the repo tool rewrites JSONs in place, which would touch published CICIoT records). |
| `rtiot_po_run.sh`, `rtiot_po_seeded.py` | replicate the rejected pseudo-open variant. The upstream trainer takes no `--seed`; the wrapper seeds `random`/`numpy`/`torch` and then calls it unmodified, so the reported PO spread is retraining variance, not a method change. |

Run from the repository root with the project virtualenv:

```bash
export PYTHONPATH=$PWD
bash scripts/paper_replication/rtiot_rerun.sh          # ~35 min on 2 vCPU
PYTHONPATH=$PWD .venv/bin/python scripts/paper_replication/rtiot_oscr_audit.py
bash scripts/paper_replication/verify_and_publish.sh   # prints the recomputed table
```
