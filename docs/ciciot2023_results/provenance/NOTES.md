# Artifact notes for the paper (added 2026-11-23, pre-submission audit)

- `calib_3seed/calib_fusion_airtight.csv` — produced by `scripts/calib_fusion_airtight.py`
  (per-seed autoencoder trained/cached per split, w=0.25 per-class prototype z + AE z).
  **This is the artifact supporting the paper's calibrated column (Table V).**
- `calib_3seed/calib_fusion_3seed_shared_ae_SUPERSEDED.csv` — the earlier run
  (`scripts/calib_fusion_3seed.py`) which loaded ONE shared autoencoder for all three seeds.
  Its three "seed" rows are therefore identical (std = 0.0000). It is kept only so that the
  history is transparent; no number in the paper should be read from it.
  `final_matrix_w025.csv` at the parent directory belongs to this superseded run.
- `rtiot_results/` — RT-IoT2022 holdout results backing Table I.
- Statistics convention: every "mean ± std over 3 seeds" in the paper is the **population**
  std (divide by n). With n=3 the sample std (divide by n-1) is about 1.22x larger; e.g. the
  h1 hybrid AUROC spread is 0.0164 (population) vs 0.0201 (sample).
- Dataset provenance: CICIoT2023 rows were read from the file recorded in
  `data/raw/CICIoT2023/` (see `provenance/dataset_files.txt`); the total row count quoted in
  the paper is the count of that training-release CSV, not of the full multi-file release.
