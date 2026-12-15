# Controlled Shading Experiments and Learning on Simulated Markets

This component investigates how market conditions affect the transferability of laboratory-trained equilibrium-price estimators, and whether heterogeneous simulation-based training improves generalization.

## Experiments

- Controlled buyer–seller shading asymmetry.
- Interaction between shading intensity and common-reference valuations.
- Extended simulation grid containing 25,000 markets.
- Size-matched comparisons of narrow and diverse training distributions.
- Direct and residual competitive equilibrium price prediction.
- Canonical (22-feature) and enriched (70-feature) representations.
- Feature-block ablation and trading-stage diagnostics.
- Frozen-model validation on previously unused valuation profiles.
- Zero-shot transfer of canonical models to OMIE electricity markets.

## Directory structure

| Directory | Contents |
|---|---|
| `shading_experiments/` | Controlled simulation experiments |
| `robust_learning/` | Training, feature ablation and evaluation scripts |
| `robust_data/grid/` | Archived grid summaries and experimental design |
| `robust_data/learning_v1/` | Canonical GBT models and results |
| `robust_data/learning_v2_rich/` | Enriched GBT models and results |
| `robust_data/feature_ablation/` | Feature-block ablation |
| `robust_data/feature_diagnostics/` | Feature and trading-stage comparisons |
| `robust_data/frozen_validation/` | Frozen-model validation |

The experiments reuse the shared simulator in `../sim/` rather than duplicating its implementation.

## Quick reproduction

From the repository root:

```bash
python reproduce.py --run --part shading
```

This verifies artifact integrity and numerically reproduces the feature diagnostics and report evidence using archived experimental outputs.

## Frozen-model validation

```bash
python reproduce.py --run --slow --only shading_frozen_validation
```

A smaller smoke test is also available:

```bash
python shading/robust_learning/validate_frozen.py --smoke --out shading/robust_data/frozen_validation_smoke
```

## Full regeneration

```bash
python reproduce.py --run --slow --only shading_grid shading_train_canonical shading_train_rich shading_ablation
```

These steps generate new simulation data and train new models in separate reproduction directories. They are computationally expensive and require fresh output directories.

For retraining directly from archived simulation features, external data acquisition, dependency versions and experimental limitations, see the [complete reproduction guide](../docs/REPRODUCE_ELECTRICITY_SHADING.md).

## Report correspondence

The experiments support Sections II-B, II-E, III-D, VI-A and the simulator robustness appendix. Report-ready numerical evidence is available in `../report_evidence/`.