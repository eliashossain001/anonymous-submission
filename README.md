# Supervision-Integrity Pilot for Preference Alignment

Code for scoring DPO preference pairs with a pool of role-prompted LLM verifiers, injecting controlled label corruption, applying admission rules, training LoRA-DPO policies, and auditing what the admission rules keep and reject.

## Contents

```
src/                                Pilot pipeline
  load_datasets.py                  HH-RLHF train/dev/test subsamples
  precompute_verifiers.py           Score all pairs (both directions) with 4 role verifiers
  create_corruption.py              Broad and trigger-targeted label corruption
  consensus_filter_precomputed.py   Admission rules (raw / single / k-of-n consensus / oracle)
  train_dpo.py                      LoRA-DPO training (DPO, cDPO, rDPO, IPO via TRL)
  evaluate_model.py                 Preference accuracy and refusal evaluation
  analyze_verifier_correlation.py   Pairwise verifier agreement
configs/                            Verifier, corruption, and DPO configuration
scripts/run_pilot_hh.sh             End-to-end pilot

analysis/scripts/                   Follow-up analyses on cached verifier scores
  e2_correlation.py, dependence.py  Shrunk error correlation, effective ensemble size
  e3_sweep.py                       Retention vs. contamination frontier over k and threshold
  random_filter_control.py          Retention-matched random-filter control
  calibration_analysis.py           Held-out calibration and discrimination
  precompute_diverse.py             Cross-backbone verifier pool
  matched_retention_fixed.py        Pool comparison at matched retention / contamination
  build_rejection_audit_sample.py,
  run_pointwise_audit.py,
  aggregate_pointwise_audit.py      Blinded rejection-set audit with independent judges
  run_seed_study.sh                 Multi-seed training study
analysis/EVIDENCE_MANIFEST.md       Reported quantity -> source artifact and script
analysis/MARGIN_RULE_SPEC.md        Pair-aware margin admission rule
analysis/VERIFIER_POOL_CARD.md      Verifier pools and measured dependence
agents/                             LLM backend and verifier base classes
docs/mathematical_framework.md      Consensus bounds and aggregation notes
```

Datasets, checkpoints, and per-pair score files are not tracked; the scripts regenerate them from the public Anthropic HH-RLHF data.

## Usage

```bash
pip install -r requirements.txt

# Data preparation -> verifier scoring -> corruption -> filtering ->
# LoRA-DPO training -> evaluation -> tables
bash scripts/run_pilot_hh.sh

# Analyses on the cached scores
cd analysis/scripts
python e2_correlation.py
python e3_sweep.py
python random_filter_control.py
python calibration_analysis.py
```

The cross-backbone pool additionally needs Gemma-2-9B-it, Mistral-7B-Instruct-v0.3, and Qwen3-4B-Instruct-2507 (`precompute_diverse.py`; 4-bit loading for the 9B model).
