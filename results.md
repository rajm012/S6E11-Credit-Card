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
| 12 | + TabPFN-3.5, TabICL-v2 (DavutKursun TFM outputs), GPT-2 storyteller seed 2027 (assembled from per-fold parts, OOF 0.95020) | LR C=0.005, 208 members | **0.95246** | **0.95272** | LMs get the largest weights (0.39 / 0.35 / 0.24) |
| 13 | same, C=0.001 / 0.002 | | 0.95207 / 0.95230 | – | C=0.005 best |
| 14 | stack fit on non-zone rows only / + spline basis on top-4 LMs | C=0.005 | 0.95253 / 0.95246 | – | splines no gain |
| 15 | **s6_f06**: fit L2 only on non-zone rows with mean top-10 logit-rank above train quantile q (label-free mask) | q=0.3/0.5/0.6/0.7/0.8 | 0.95254/.95259/**.95259**/.95259/.95262 | **0.95326** (q=0.6) | focus on the hard region; low rows still scored by the same model |
| 16 | + public banks bizziberri (digit-TE trees), sometimessubodh (10 GBDT/MLP), amanatar s24 BPE; amanatar blends excluded | s7_f06 | 0.95261 | – | noise-level gain |
| 17 | + own hard-region specialists (GLM / LGB-3 fit on top-50% rows) | s8_f06 | 0.95263 | – | specialists: GLM deduped, LGB weight −0.02; no gain |

Wall: public notebooks validated on labelled rows plateau at nested CV ≈ 0.9526 (DavutKursun, goodpjw2008, alexchilton).
Extra GPT-2 seeds (31, 777, 4242) were queued on a Kaggle TPU; only seed 31 finished, after work paused, and it was never stacked.

## Final result (competition closed 2026-11-30 23:59 UTC)

**Rank 10 / 3,768 teams**, private AUC 0.94975 (s6_f06). Top 3: 0.95019 / 0.95006 / 0.95006; gap to 3rd 0.00031.

| Submission | Nested CV | Public | Private |
|---|---|---|---|
| s6_f06 (focused LR stack) | 0.95259 | 0.95326 | **0.94975** |
| s5_lr | 0.95246 | 0.95272 | 0.94961 |
| stack_v1 | 0.95229 | 0.95262 | 0.94945 |
| glm_te | 0.94913 | 0.94870 | 0.94630 |

- CV, public and private order agree for all four submissions: the nested-CV validation was honest, and the focus trick held on private (+0.00014 over s5_lr).
- Final two submissions were never selected by hand; s6_f06 was the best private score regardless.
- Work paused 2026-11-27 at the user's request. GPT-2 seed 31 finished on Kaggle but was never stacked; seeds 777 and 4242 never ran. Each GPT-2 seed had added roughly +0.0001 to the stack.
