# Zero-shot canonical simulator-to-OMIE transfer
Run from project root:

```
python shading/robust_learning/evaluate_omie_transfer.py
```

Uses existing 22-feature `learning_v1` checkpoints and the OMIE follow-up checkpoints; no training. The original lab model prediction is reconstructed as a normalization check. Evaluates the final 30-minute VWAP only when its window is prospective, on matched contracts. All December results are descriptive; second-half results align with the earlier OMIE chronological experiment. Last trade is evaluated on a separate common subset. The 70-feature model is not evaluated because the OMIE checkpoint table does not provide matching waiting/executed participant-level features. The 22-feature representation is also not semantically identical: the simulator keeps the latest quote per participant, while OMIE uses cumulative submissions. This is an approximate transfer test, not ground-truth CEP validation. No model selection on OMIE. Report intervals as exploratory, conditional on fitted models and limited delivery days.
