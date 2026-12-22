# Causal Drivers, Underreporting, and Deep Tabular Attention Modeling of Technology-Facilitated Violence Against Women

A self-contained, reproducible R analysis pipeline for estimating underreporting magnitudes (the "dark figure" of crime) and identifying causal drivers of non-reporting in Technology-Facilitated Violence Against Women (TF-VAW).

This repository accompanies the manuscript by **Okechukwu J. Obulezi, Chinyere P. Okechukwu, and Leona Adimchi Ndukwu-Odinakachi**.

---

## Overview

The pipeline (`Script for TFV against women analysis.R`) integrates:
1. **Macro-Digital Surveillance:** Live retrieval of World Bank Open Data API indicators (2010–2025) for Nigeria (`IT.NET.USER.ZS`, `IT.CEL.SETS.P2`, `SG.GEN.PARL.ZS`, `RL.EST`).
2. **Doubly Robust Causal Inference:** Targeted Maximum Likelihood Estimation (`tmle`) with `SuperLearner` ensembles (`SL.glm`, `SL.glmnet`) to estimate Average Treatment Effects (ATE) on non-reporting.
3. **Multi-Paradigm Predictive Benchmarking:** Compares Logistic Regression, Elastic Net (`glmnet`), Generalized Additive Models (`mgcv`), ExtraTrees (`ranger`), a PyTorch Feature Tokenizer Transformer (`torch` FT-Transformer) with multi-head self-attention, and a convex Super Ensemble.
4. **Correlation-Robust Explainability:** Permutation feature importance and first-order Accumulated Local Effects (ALE) via `iml`.
5. **Dark-Figure Reconstruction:** Inverse Probability of Reporting Weighting (IPRW) to recover latent incident totals across abuse typologies, regions, and years.
6. **Class-Conditional Uncertainty Quantification:** Mondrian conformal prediction ($\alpha = 0.10$) guaranteeing finite-sample marginal coverage separately for reported and unreported incidents, plus anomaly flagging.

Executing the script automatically generates and exports **36 CSV summary tables** and **36 high-resolution publication figures (300 DPI)**.

---

## Repository Structure

When executed, the script creates the following directory layout:

```text
TFV against women/
├── Script for TFV against women analysis.R
├── data/
│   ├── 01_wb_digital_gender/
│   │   └── wb_digital_gender_2010_2025.csv
│   └── 02_tfvaw_corpus/
│       ├── tfvaw_real_data.csv        # Optional: place external survey microdata here
│       └── tfvaw_corpus_20k.csv       # Generated benchmark corpus (N = 20,000)
└── tfvaw_outputs/
    ├── tables/                        # Table_01 to Table_36 (.csv)
    └── figures/                       # Fig_01 to Fig_36 (.png, 300 DPI)
