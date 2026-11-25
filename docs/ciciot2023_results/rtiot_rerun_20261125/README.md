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

| holdout | base AUROC (this run) | hybrid AUROC (this run) | published in paper (Aug run) |
|---|---|---|---|
| H1 ARP-Spoofing | 0.9859 +- 0.0005 | 0.9905 +- 0.0002 (fused-score OSCR 0.9898) | 0.9855 +- 0.0029 / 0.9925 +- 0.0005 |
| H2 Recon        | 0.9789 +- 0.0041 | 0.9857 +- 0.0006 | 0.9842 +- 0.0038 / 0.9850 +- 0.0030 |
| H3 DoS          | 0.9796 +- 0.0137 | 0.9981 +- 0.0005 | 0.9113 +- 0.0462 / 0.9972 +- 0.0013 |

Reading: the qualitative finding replicates — the prototype-only base is weaker and much less stable
than the fused hybrid, and on H3 (DoS-as-unknown) the hybrid is +0.019 with a 27x tighter spread here.
The numerical differences are retraining variance, not a method change; the largest is H3 base
(0.9796 here vs 0.9113 published), where the August run drew one unstable seed. This is why the
artifact, not the prose, is authoritative.

`base_rt_h*_s*.json` = per-seed base (prototype-only) metrics from `evaluate_edgeproto_extended.py`;
`rt_h*_s*_Hybrid-*_results.json` = per-seed hybrid metrics for all four fusion rules;
`base_scores.csv` / `rtiot_summary.csv` = aggregations (population std over 3 seeds).
