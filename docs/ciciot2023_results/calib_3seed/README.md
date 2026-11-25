# Calibration artifacts and which numbers they support

`calib_fusion_airtight.py` (per-seed autoencoder, per-class prototype z-score, w=0.25) produced
`calib_fusion_airtight.csv`. `summary_airtight.csv` recomputes the means/spreads from it:

| holdout | mean AUROC | pop. std | per seed |
|---|---|---|---|
| h1_mirai | 0.9513 | 0.0153 | 0.9326 / 0.9514 / 0.9700 |
| h2_recon | 0.7866 | 0.0216 | 0.7591 / 0.8120 / 0.7886 |
| h3_spoofing | 0.7306 | 0.0397 | 0.6798 / 0.7767 / 0.7352 |
| h4_web_bruteforce | 0.7727 | 0.0057 | 0.7647 / 0.7755 / 0.7779 |
| h5_dos | 0.5819 | 0.0169 | 0.5751 / 0.6051 / 0.5655 |
| h5b_dos_ddos | 0.6822 | 0.0291 | 0.6915 / 0.7123 / 0.6428 |

These are exactly the six values of the "Calibrated (3-seed)" column of the paper's calibration table
(0.951+-0.015, 0.787+-0.022, 0.731+-0.040, 0.773+-0.006, 0.582+-0.017, 0.682+-0.029).

`calib_fusion_3seed_shared_ae.csv` is the earlier variant that loaded ONE shared autoencoder for all
three seeds; its parent-directory twin `../final_matrix_w025.csv` came from a still-earlier run whose
model files had been overwritten, which is why its three "seed" rows are identical (std = 0.0000).
Neither of those two files supports the paper's calibration numbers and neither should be cited for them.
