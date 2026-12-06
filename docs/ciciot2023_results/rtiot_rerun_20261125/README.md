# RT-IoT2022 replication run (2026-11-25)

Why this exists: the August RT-IoT2022 runs that produced the paper's RT-IoT table were never
committed as artifacts (no result files remain on the research VM, and none are in this repo's
history over all 48 commits). To make the claim verifiable, the pipeline was re-run from the
raw dataset, which is bit-identical to the file used in August:
`SHA256 956956c09c1764584fa08acd0f6876475626bcedcd6a6b1f8c492c2e9a2089ea` (see `raw_data.sha256`).

Protocol, unchanged: `prepare_rtiot2022.py` (conservative_no_ports, BruteForce excluded at 37 samples),
`make_splits.py` (70/10/20, random_state=42, scaler fit on train only), `train_edgeproto.py`
(30 epochs, patience 6), `evaluate_edgeproto_hybrid.py` (per-seed autoencoder, four fusion rules).
Resulting split sizes reproduce the recorded August ones exactly: 80,731 / 11,535 / 23,064 / 7,750 for H1.

## Main RT-IoT2022 results (3 seeds: 42, 123, 2025; population std)

| holdout | base AUROC | hybrid AUROC (Mean-50-50) | hybrid OSCR (fused-score audited) | prior Aug run (unarchived) |
|---|---|---|---|---|
| H1 ARP-Spoofing | 0.9859 +- 0.0005 | 0.9905 +- 0.0002 | 0.9898 +- 0.0002 | 0.9855 +- 0.0029 / 0.9925 +- 0.0005 / 0.9917 |
| H2 Recon        | 0.9789 +- 0.0041 | 0.9857 +- 0.0006 | 0.9835 +- 0.0006 | 0.9842 +- 0.0038 / 0.9850 +- 0.0030 / 0.9857 |
| H3 DoS          | 0.9796 +- 0.0137 | 0.9982 +- 0.0007 | 0.9502 +- 0.0098 | 0.9113 +- 0.0462 / 0.9972 +- 0.0013 / 0.9362 |

`oscr_audited*.csv` was produced by reusing the repo's own audit path
(`audit_hybrid_metrics.get_edgeproto_correctness` + `compute_oscr`), because
`evaluate_edgeproto_hybrid.py` computes `oscr_val` once, outside the fusion-rule loop, from the base
model's softmax confidence and writes that same number into all four rule records; the audited
column is the OSCR of the *fused* score, which is what the paper's Table I reports.

## Pseudo-open variant (rejected)

Replicated via `scripts/paper_replication/rtiot_po_run.sh` + `rtiot_po_seeded.py` (same splits,
seeds 42/123/2025):

| holdout | PO AUROC | per-seed |
|---|---|---|
| H1 ARP-Spoofing | 0.9837 +- 0.0025 | 0.9817 / 0.9823 / 0.9873 |
| H2 Recon        | 0.9850 +- 0.0025 | 0.9835 / 0.9830 / 0.9885 |
| H3 DoS          | 0.9561 +- 0.0269 | 0.9931 / 0.9455 / 0.9299 |

Reading: the qualitative finding replicates — the prototype-only base is less stable than the fused
hybrid, and on H3 (DoS-as-unknown) fusion gives +0.019 AUROC with a 19.6x tighter seed spread
(0.0137 -> 0.0007). The pseudo-open variant is lower than the hybrid on all three holdouts and shows
much higher variance on H3 (0.0269 vs 0.0007).

File guide:
- `base_rt_h*_s*.json` = per-seed base (prototype-only) metrics from `evaluate_edgeproto_extended.py`
- `rt_h*_s*_Hybrid-*_results.json` = per-seed hybrid metrics for all four fusion rules
- `base_scores.csv` / `rtiot_summary.csv` = AUROC/raw-eval aggregations (population std over 3 seeds)
- `oscr_audited.csv` / `oscr_audited_summary.csv` = fused-score OSCR recomputation
- `po_rt_h*_s*.json` / `po_summary.csv` = pseudo-open variant per-seed JSONs and 3-seed summary
