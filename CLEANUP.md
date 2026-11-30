# Repository cleanup / 2026-11-30

Original snapshot: [archive/pre-cleanup-20261130](https://github.com/wenjie-caii/ot-hiwa/tree/archive/pre-cleanup-20261130) (commit 1da8ac7946fa801bdaa185200df876aaf50868a3). No experimental values or algorithms were edited. Historical paths listed below are preserved verbatim on that branch. If an older report references a removed path, consult that snapshot. Archived workflows are intentionally no longer runnable from the cleanup branch; restore from the snapshot if needed.

## Archived items

- [results_ADMM_mu_0.05_FA5_RAW5](https://github.com/wenjie-caii/ot-hiwa/tree/archive/pre-cleanup-20261130/experiments/hyser/expanded_five_trials/results_ADMM_mu_0.05_FA5_RAW5)
- [results_ADMM_mu_0.5_FA5_RAW5](https://github.com/wenjie-caii/ot-hiwa/tree/archive/pre-cleanup-20261130/experiments/hyser/expanded_five_trials/results_ADMM_mu_0.5_FA5_RAW5)
- [results_ADMM_mu_0.5_PCA5_RAW5](https://github.com/wenjie-caii/ot-hiwa/tree/archive/pre-cleanup-20261130/experiments/hyser/expanded_five_trials/results_ADMM_mu_0.5_PCA5_RAW5)
- [results_local_ADMM_FA5_300](https://github.com/wenjie-caii/ot-hiwa/tree/archive/pre-cleanup-20261130/experiments/hyser/expanded_five_trials/results_local_ADMM_FA5_300)
- [results_local_ADMM_sanity](https://github.com/wenjie-caii/ot-hiwa/tree/archive/pre-cleanup-20261130/experiments/hyser/expanded_five_trials/results_local_ADMM_sanity)
- [results_local_ADMM_warm300_FA5_RAW5](https://github.com/wenjie-caii/ot-hiwa/tree/archive/pre-cleanup-20261130/experiments/hyser/expanded_five_trials/results_local_ADMM_warm300_FA5_RAW5)
- [results_local_ADMM_warm300_PCA5_RAW5](https://github.com/wenjie-caii/ot-hiwa/tree/archive/pre-cleanup-20261130/experiments/hyser/expanded_five_trials/results_local_ADMM_warm300_PCA5_RAW5)
- [results_full1000_preflight_FA5_RAW5](https://github.com/wenjie-caii/ot-hiwa/tree/archive/pre-cleanup-20261130/experiments/hyser/expanded_five_trials/results_full1000_preflight_FA5_RAW5)
- [results_full1000_positive_Q_fold3](https://github.com/wenjie-caii/ot-hiwa/tree/archive/pre-cleanup-20261130/experiments/hyser/expanded_five_trials/results_full1000_positive_Q_fold3)

- Six historical ADMM pilot/regression workflows; final fivefold workflows remain.
- Unrelated nasopharyngeal cancer meta-analysis files (four files).
- The positive-Q fold3 output is byte-for-byte identical to the corresponding four files in `results_formal_full1000_Qfixed/individual_runs/hyser-qfixed-PCA5_RAW5-f3-s42/`.

## Current navigation

- [Core algorithms](src/), [tests](tests/), [paper PDFs](papers/), [manuscript](Writing/).
- [GC-HiWA v2 reproducibility guide](docs/GC-HiWA_v2_仓库说明与复现指南.md).
- [Hyser protocol](experiments/hyser/README.md), [five-trial experiments](experiments/hyser/expanded_five_trials/README.md), [corrected 1000-point fivefold results](experiments/hyser/expanded_five_trials/results_formal_full1000_Qfixed/final/), [SA/WA/DAD comparison](experiments/hyser/expanded_five_trials/results_3D_5D_unified/sa_wa_dad_full1000/).
- [DANDI experiment](projects/dandi-000138-hiwa-4d/README.md).

## Exact archived paths (52 files, 26863012 bytes)

- `.github/workflows/hyser-admm-mu-audit.yml`
- `.github/workflows/hyser-full1000-local-admm-preflight.yml`
- `.github/workflows/hyser-local-admm-300step.yml`
- `.github/workflows/hyser-local-admm-sanity.yml`
- `.github/workflows/hyser-local-admm-warmstart-audit.yml`
- `.github/workflows/hyser-positive-support-q-audit.yml`
- `docs/research/figures/npc_adjuvant_capecitabine_meta/forest_plot.png`
- `docs/research/figures/npc_adjuvant_capecitabine_meta/summary.json`
- `docs/research/鼻咽癌_辅助卡培他滨_随机证据更新Meta_2026-07-27.md`
- `experiments/hyser/expanded_five_trials/results_ADMM_mu_0.05_FA5_RAW5/README_ZH.md`
- `experiments/hyser/expanded_five_trials/results_ADMM_mu_0.05_FA5_RAW5/local_ADMM_results.json`
- `experiments/hyser/expanded_five_trials/results_ADMM_mu_0.05_FA5_RAW5/local_ADMM_summary.json`
- `experiments/hyser/expanded_five_trials/results_ADMM_mu_0.05_FA5_RAW5/partial_results.json`
- `experiments/hyser/expanded_five_trials/results_ADMM_mu_0.5_FA5_RAW5/README_ZH.md`
- `experiments/hyser/expanded_five_trials/results_ADMM_mu_0.5_FA5_RAW5/local_ADMM_results.json`
- `experiments/hyser/expanded_five_trials/results_ADMM_mu_0.5_FA5_RAW5/local_ADMM_summary.json`
- `experiments/hyser/expanded_five_trials/results_ADMM_mu_0.5_FA5_RAW5/partial_results.json`
- `experiments/hyser/expanded_five_trials/results_ADMM_mu_0.5_PCA5_RAW5/README_ZH.md`
- `experiments/hyser/expanded_five_trials/results_ADMM_mu_0.5_PCA5_RAW5/local_ADMM_results.json`
- `experiments/hyser/expanded_five_trials/results_ADMM_mu_0.5_PCA5_RAW5/local_ADMM_summary.json`
- `experiments/hyser/expanded_five_trials/results_ADMM_mu_0.5_PCA5_RAW5/partial_results.json`
- `experiments/hyser/expanded_five_trials/results_full1000_positive_Q_fold3/README_ZH.md`
- `experiments/hyser/expanded_five_trials/results_full1000_positive_Q_fold3/local_ADMM_results.json`
- `experiments/hyser/expanded_five_trials/results_full1000_positive_Q_fold3/local_ADMM_summary.json`
- `experiments/hyser/expanded_five_trials/results_full1000_positive_Q_fold3/partial_results.json`
- `experiments/hyser/expanded_five_trials/results_full1000_preflight_FA5_RAW5/README_ZH.md`
- `experiments/hyser/expanded_five_trials/results_full1000_preflight_FA5_RAW5/local_ADMM_results.json`
- `experiments/hyser/expanded_five_trials/results_full1000_preflight_FA5_RAW5/local_ADMM_summary.json`
- `experiments/hyser/expanded_five_trials/results_full1000_preflight_FA5_RAW5/partial_results.json`
- `experiments/hyser/expanded_five_trials/results_local_ADMM_FA5_300/FA5_RAW5_hard_fold1_seed42_original_ADMM_Q.npz`
- `experiments/hyser/expanded_five_trials/results_local_ADMM_FA5_300/FA5_RAW5_soft05_fold1_seed42_original_ADMM_Q.npz`
- `experiments/hyser/expanded_five_trials/results_local_ADMM_FA5_300/README_ZH.md`
- `experiments/hyser/expanded_five_trials/results_local_ADMM_FA5_300/local_ADMM_results.json`
- `experiments/hyser/expanded_five_trials/results_local_ADMM_FA5_300/local_ADMM_summary.json`
- `experiments/hyser/expanded_five_trials/results_local_ADMM_FA5_300/partial_results.json`
- `experiments/hyser/expanded_five_trials/results_local_ADMM_sanity/FA5_RAW5_hard_fold1_seed42_original_ADMM_Q.npz`
- `experiments/hyser/expanded_five_trials/results_local_ADMM_sanity/FA5_RAW5_soft05_fold1_seed42_original_ADMM_Q.npz`
- `experiments/hyser/expanded_five_trials/results_local_ADMM_sanity/PCA5_RAW5_hard_fold1_seed42_original_ADMM_Q.npz`
- `experiments/hyser/expanded_five_trials/results_local_ADMM_sanity/PCA5_RAW5_soft05_fold1_seed42_original_ADMM_Q.npz`
- `experiments/hyser/expanded_five_trials/results_local_ADMM_sanity/README_ZH.md`
- `experiments/hyser/expanded_five_trials/results_local_ADMM_sanity/local_ADMM_results.json`
- `experiments/hyser/expanded_five_trials/results_local_ADMM_sanity/local_ADMM_summary.json`
- `experiments/hyser/expanded_five_trials/results_local_ADMM_sanity/partial_results.json`
- `experiments/hyser/expanded_five_trials/results_local_ADMM_warm300_FA5_RAW5/README_ZH.md`
- `experiments/hyser/expanded_five_trials/results_local_ADMM_warm300_FA5_RAW5/local_ADMM_results.json`
- `experiments/hyser/expanded_five_trials/results_local_ADMM_warm300_FA5_RAW5/local_ADMM_summary.json`
- `experiments/hyser/expanded_five_trials/results_local_ADMM_warm300_FA5_RAW5/partial_results.json`
- `experiments/hyser/expanded_five_trials/results_local_ADMM_warm300_PCA5_RAW5/README_ZH.md`
- `experiments/hyser/expanded_five_trials/results_local_ADMM_warm300_PCA5_RAW5/local_ADMM_results.json`
- `experiments/hyser/expanded_five_trials/results_local_ADMM_warm300_PCA5_RAW5/local_ADMM_summary.json`
- `experiments/hyser/expanded_five_trials/results_local_ADMM_warm300_PCA5_RAW5/partial_results.json`
- `experiments/meta_analysis/run_npc_adjuvant_capecitabine_meta.py`
