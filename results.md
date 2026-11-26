# Experiment log

| # | model | features | CV AUC | public LB | notes |
|---|---|---|---|---|---|
| 1 | LGB 63 leaves | raw | fold0 0.94386 (stopped) | – | deep trees lose here; slow |
| 2 | GLM (logistic) | in-fold TE logits of 56 keys (exact values + digit keys), m=30 | **0.94913** | **0.94870** | first submission, CV≈LB |
| 3 | XGB depth 2 | TE + raw + counts | fold0 0.94891 | – | m=10/100/300 ≈ same; raw features +0.0009 |
| 4 | XGB depth 2 | + 28 pair keys (level 2) | fold0 0.94846 | – | pair keys hurt → target ~additive |
| 5 | LGB 3 leaves | TE + raw + counts | fold0 0.94920 | – | running 5-fold |

Discussion intel (2026-11-26): honest CV ceiling ≈ 0.952–0.953; LB 0.96+ attributed to probing by new accounts.
Original data hurts. Shallow trees (2–4 leaves) best. Digit keys + per-value TE are the main signal.
| 6 | sparse one-hot L2 LR (GAM) | one weight per key value | fold0 0.94421 | – | uniform L2 can't fit mixed cardinalities; dropped |
| 7 | **stack_v1**: nested-CV LR (C=0.05) on logit-ranks | 142 members: own GLM + 8 public CC0 OOF banks (same folds, verified) + zero-fraud zones | **0.95229** | **0.95262** | zones +0.00006 |
| 8 | LGB 3 leaves (own) | TE + raw + counts | 0.95017 | – | folds .94921/.95062/.95526/.95113/.94495 |
| 9 | stack LR, 202 members (+alexchilton, xiffly npz, weni BPE/TabM, RealMLP, next2060) | C=0.05 / 0.005 / 0.5 | 0.95232 / **0.95238** / 0.95236 | – | flat in C |
| 10 | stack LightGBM L2 (4 leaves) + 5 raw cols | – | 0.95167 | – | worse than LR |
| 11 | stack LR top-40 / top-100 members | C=0.005 | 0.95156 / 0.95217 | – | weak-but-diverse members matter |
