# Task (9 Dec 2026): credit-risk downstream task on FM embeddings (3 approaches)

This task tests whether embeddings from our pragmatiq foundation model (FM) can predict credit risk:

> Will this customer default in the 12 months after the cut date?

We train small models (LR, GBDT, MLP) on the FM embeddings and test them in three ways, which differ in how much of the future the FM and the models have seen.

## Contents

| File | What it is |
| --- | --- |
| `credit_risk/labels.py` | Builds the labels from the raw `product_snapshot` and `customer_profile` tables |
| `downstream_task_approach1.ipynb` | Approach 1, run with outputs: FM trained on all data, random split by customer |
| `downstream_task_approach2.ipynb` | Approach 2, run with outputs: FM trained before 2027-10-01, test on the following year |
| `downstream_task_approach3.ipynb` | Approach 3, run with outputs: FM trained before 2027-10-01, random split by customer inside the following year |
| `outputs/approach{1,2,3}/` | Loss curves: FM pretraining, LR, GBDT and MLP |

The three notebooks are the same notebook run with `APPROACH = 1`, `2` and `3` in the first code cell.

## The three approaches

The data covers 2025-10-01 to 2028-09-30 (3 years, 9,585 customers with events).

| | FM pretrained on | Label cut date(s) | Train / test |
| --- | --- | --- | --- |
| **1** | all data (2025-10 to 2028-09) | 2026-10-01 and 2027-10-01 | random split by customer (about 2/3 train, 1/3 test) |
| **2** | events before **2027-10-01** | 2026-10-01 (train), 2027-10-01 (test) | by time: train on the 2026 cut, test on the following year |
| **3** | events before **2027-10-01** | 2027-10-01 only | random split by customer (about 2/3 train, 1/3 test) |

```
            2025-10-01        2026-10-01        2027-10-01        2028-09-30
               |-----------------|-----------------|-----------------|
FM (2, 3):     [========= events before 2027-10-01 ========]
Cut 2026-10:   [  history (input)][ 12m label window]
Cut 2027-10:   [  history (input) ..................][ 12m label window]
```

In every approach, a customer's embedding uses **only events before their cut date**. In approach 1 the FM itself was pretrained on the label windows too. Approaches 2 and 3 remove that.

## How it works

1. **Labels** (`credit_risk/labels.py`): one row per customer per cut date.
   - `label = 1` if any of the customer's products reaches **90+ days past due**, or is charged off, within 12 months after the cut.
   - The exact day a product passes 90 days is `delinquency_start_date + 90 days`. This matches the snapshots in the data to within one day.
   - Population: relationship open at the cut, at least one product snapshot and one event before the cut, and **no default before the cut**.
2. **Embeddings**: `embed_users(..., cutoffs=eval_ts)` drops every event on or after the cut date before encoding. Each embedding is 192 numbers.
3. **Split**: approaches 1 and 3 split by customer, so no customer is in both train and test. Approach 2 splits by cut date.
4. **Models**: logistic regression (`C=1.0`), GBDT (`HistGradientBoostingClassifier`, 300 trees, learning rate 0.05) and MLP (192→128→64→1, dropout 0.3, `pos_weight`, early stopping).
5. **Scoring**: ROC-AUC, PR-AUC and recall@5% (the share of all defaulters found in the top 5% of scores). Each comes with a 95% range from resampling the test set 1,000 times.
6. **Loss curves**:
   - **LR**: train vs test loss across `C`.
   - **GBDT**: train vs test loss after each tree.
   - **MLP**: train vs held-out loss per epoch.
   - **FM pretraining**: loss and masked-token accuracy from the training log.

### FM for approaches 2 and 3

This FM was built with the same recipe as the approach 1 FM (`real10k_small`), using only data before the cutoff:

```bash
pragmatiq ingest run ~/pragma/10k_data --mapping work/real_10k/mapping.yaml \
    --out work/real_10k_cut2027 --now 2027-09-30T23:59:59.999999
pragmatiq tokenize work/real_10k_cut2027 --out work/tokenized_real_10k_cut2027 --n-workers 3
pragmatiq pretrain work/tokenized_real_10k_cut2027 --name real10k_cut2027 \
    --model-size small --runs-root work/runs
```

`--now` is set 1 µs before midnight on purpose. Intake drops only events strictly *after* `now`, and many snapshots are stamped 2027-10-01 00:00, so `--now 2027-10-01` would keep them. The latest event in the output is 2027-09-30 23:59:58.

| | Approach 1 FM (`real10k_small`) | Approach 2/3 FM (`real10k_cut2027`) |
| --- | --- | --- |
| Events | 29.8M | 21.7M |
| Customers | 9,585 | 9,381 |
| Tokens | 352M | 208M |
| Vocabulary | 8,569 | 12,126 |
| Steps (1 epoch, model size `small`) | 1,302 | 768 |
| Final loss / masked-token accuracy | 1.70 / 0.83 | 2.17 / 0.73 |

## Results

### Labels

| Cut date | Customers | Defaulters | Default rate |
| --- | --- | --- | --- |
| 2026-10-01 | 8,605 | 42 | 0.49% |
| 2027-10-01 | 9,036 | 42 | 0.46% |

Across both cuts, 22 of the 84 defaulters were already past due (1–89 days) at the cut.

| Approach | Train rows (defaulters) | Test rows (defaulters) |
| --- | --- | --- |
| 1 | 11,761 (56) | 5,880 (28) |
| 2 | 8,605 (42) | 9,036 (42) |
| 3 | 6,024 (28) | 3,012 (14) |

### Model scores on the test set (95% range in brackets)

| Approach | Model | ROC-AUC | PR-AUC | Recall@5% | Caught in top 5% |
| --- | --- | --- | --- | --- | --- |
| 1 | LR | 0.710 (0.620–0.792) | 0.014 | 0.071 | 2 of 28 |
| 1 | GBDT | 0.601 (0.509–0.695) | 0.015 | 0.143 | 4 of 28 |
| 1 | MLP | 0.699 (0.622–0.775) | 0.011 | 0.107 | 3 of 28 |
| 2 | LR | 0.736 (0.647–0.822) | 0.030 | 0.310 | 13 of 42 |
| 2 | GBDT | 0.677 (0.574–0.774) | 0.018 | 0.214 | 9 of 42 |
| 2 | **MLP** | **0.807 (0.746–0.864)** | 0.025 | 0.238 | 10 of 42 |
| 3 | LR | 0.714 (0.580–0.822) | 0.016 | 0.214 | 3 of 14 |
| 3 | GBDT | 0.629 (0.500–0.757) | 0.010 | 0.143 | 2 of 14 |
| 3 | MLP | 0.705 (0.565–0.839) | 0.011 | 0.143 | 2 of 14 |

A random guess scores 0.5 ROC-AUC, about 0.005 PR-AUC (the default rate) and 0.05 recall@5%.

### What the loss curves show

| | Approach 1 | Approach 2 | Approach 3 |
| --- | --- | --- | --- |
| FM pretraining | flat from about step 800 | accuracy still rising at the end | same FM as approach 2 |
| LR: best `C` for test loss (used: 1.0) | 0.001–0.01 | 0.1 | 0.03–0.1 |
| GBDT: tree with the lowest test loss | 5 (of 24, see below) | 21 (of 300) | 7 (of 300) |
| MLP: best epoch / stopped at | 19 / 35 | 28 / 44 | 6 / 22 |

## Observations

1. **The FM embeddings carry some default signal, but not much.** ROC-AUC is 0.6–0.8, well above random, but PR-AUC stays at 0.01–0.03. The top of the list is mostly false alarms: in every approach, at most 2 of the 10 highest-scored customers are defaulters.
2. **Approach 2 gives the best and most reliable result** (MLP 0.807, LR catching 13 of 42 in the top 5%). It has the most test defaulters (42), so its ranges are the narrowest. It does this even though its FM is less trained (accuracy 0.73 vs 0.83).
3. **The FM seeing the label period (approach 1) did not visibly help.** Approach 1 is no better than approaches 2 and 3. Any optimism from pretraining on future data is smaller than the noise here.
4. **Approach 3 has too few defaulters to judge.** Its test set has 14 defaulters, and the ROC-AUC ranges are about 0.25 wide.
5. **All models overfit, and GBDT the most.**
   - GBDT test loss is lowest after only 5–21 trees and rises from there, while training loss falls to almost zero.
   - LR at `C=1.0` is on the overfitting side in all three approaches.
   - MLP held-out loss is noisy.
   The main cause is the very small number of training defaulters (28–56).
6. **GBDT scores lowest in every approach.** With so few defaulters, the simpler LR and MLP do better.

## Points to note

- **The FM losses can't be compared directly.** The two FMs have different tokenizers and vocabularies (8,569 vs 12,126), so 1.70 vs 2.17 is not like for like. The approach 2/3 FM also ran 768 steps against 1,302, because it has less data and both runs were one epoch.
- **GBDT ran only 24 trees in approach 1, not 300.** scikit-learn switches on its own early stopping when there are more than 10,000 training rows (approach 1 has 11,761). Approaches 2 and 3 have fewer rows, so they ran all 300 trees.
- **Model settings are not tuned.** They are the notebook's original settings, and the loss curves are diagnostics only. Tuning on the test set would make the scores look better than they are.
- **Approach 2 has the same customers in train and test**, at different cut dates. Customers who defaulted before a cut are not scored at that cut, so no test defaulter was a training defaulter.
- **Small leak through profiles:** the static profile fields, e.g. `kyc_risk_rating`, hold their latest values rather than their values at the cut date. This applies to all three approaches.
- **Paths:** the notebooks read data from `~/pragma/` on the team VM, as set in the first code cell. To rerun, update those paths and the `APPROACH` value.

## Possible improvements

- **More training defaulters**: add more cut dates (e.g. quarterly) whose label windows still end before the test period.
- **Pick model settings on a validation split, not the test set**: e.g. `C` for LR and the number of trees for GBDT.
- **Train the approach 2/3 FM longer**: its accuracy was still rising. The same number of steps as approach 1 would make the two FMs a fairer comparison.
- **Repeat over several random splits and seeds** for approaches 1 and 3, to show how much the scores move between splits.
