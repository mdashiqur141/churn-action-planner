# churn-action-planner

Predicts which customers are likely to leave and turns the prediction into a
decision a retention team can act on: whom to contact, in what order, why each
customer was flagged, and whether contacting them is worth the cost. It is
meant for analysts at subscription businesses who have a customer table with a
churn flag and want a costed contact list instead of a bare risk score.

## Data

The repository includes a real data set so that everything runs offline.

- **Source:** *Iranian Churn*, UCI Machine Learning Repository
  (https://doi.org/10.24432/C5JW3Z), licence CC BY 4.0. 3,150 customers of an
  Iranian telecom company; usage, complaints, tariff and status aggregated over
  nine months, and whether the customer had churned three months later.
- **File:** `data/customer_churn.csv`, unchanged from the publisher. Provenance
  and checksum are in [`data/SOURCE.md`](data/SOURCE.md).
- **Preparation:** 300 exact duplicate rows are dropped (the file has no
  customer identifier, and duplicates on both sides of a train/test split would
  flatter the model), leaving 2,850 customers with a churn rate of 15.6%.
  `Age Group` is not used because it is a relabelling of `Age`.

## Method

1. **Split.** 75% training, 25% hold-out, stratified by churn, fixed seed.
2. **Models.** Logistic regression (standardised inputs) and gradient boosting
   (scikit-learn defaults). The model with the higher out-of-fold ROC AUC on
   the training part is chosen; the hold-out plays no part in that choice.
3. **Scores.** ROC AUC, PR AUC (average precision), Brier score, and a
   calibration error (mean gap between predicted and observed churn rate over
   fifths of customers ordered by predicted risk). The baseline gives every
   customer the training churn rate.
4. **Economics.** Contacting a customer costs `offer_cost`. If the customer
   would have churned, the offer keeps them with probability `save_rate`, which
   is worth their `Customer Value`. Expected net value of a contact:
   `p × save_rate × value − offer_cost`. **The defaults (cost 10, save rate
   30%) are illustrative assumptions, not measured figures**, and the data set
   does not state the unit of `Customer Value`.
5. **Threshold.** The contact threshold on predicted probability is the one
   with the highest realised net value on out-of-fold predictions for the
   training customers. It is then applied, unchanged, to the hold-out.
6. **Reasons.** For each flagged customer, each feature is replaced in turn by
   the training median and the change in predicted log-odds is recorded. The
   three features that raise the risk most are listed, and the first one is
   mapped to a suggested first step (table in `src/churnplan/explain.py`).

## Quick start

```
pip install -e .[dev]
python -m pytest -q
python -m churnplan evaluate
python -m churnplan plan --offer-cost 10 --save-rate 0.3 --top 10 --out out
```

To download the data again: `pip install -e .[fetch]` and
`python scripts/fetch_data.py`.

## Results on the real data

All figures are from runs of the commands above on the included file
(December 2026): 2,137 training customers, 713 hold-out customers.

**Hold-out scores** (`evaluate`)

| Model | ROC AUC | PR AUC | Brier | Calibration error |
|---|---|---|---|---|
| Baseline (churn rate for everyone) | 0.500 | 0.157 | 0.132 | 0.001 |
| Logistic regression | 0.933 | 0.778 | 0.066 | 0.006 |
| Gradient boosting | 0.973 | 0.896 | 0.044 | 0.013 |

Out-of-fold ROC AUC on the training part was 0.931 and 0.973, so gradient
boosting was chosen. Its calibration on the hold-out, by fifths of predicted
risk:

| Customers | Mean predicted | Observed churn rate |
|---|---|---|
| 143 | 0.003 | 0.000 |
| 143 | 0.009 | 0.000 |
| 143 | 0.019 | 0.000 |
| 142 | 0.087 | 0.092 |
| 142 | 0.667 | 0.697 |

**Contact policies on the hold-out** (`plan`, cost 10, save rate 30%, threshold
0.250 chosen on training data)

| Policy | Contacted | Churners reached | Precision | Net value |
|---|---|---|---|---|
| Contact no one | 0 | 0 | – | 0 |
| Contact everyone | 713 | 112 | 15.7% | −1,946 |
| Probability threshold | 137 | 97 | 70.8% | 2,835 |
| Positive expected value per customer | 102 | 78 | 76.5% | 3,545 |

Two things stand out. Contacting everyone loses money under these assumptions.
And the simple per-customer rule (contact when `p × save_rate × value` exceeds
the cost) did better here than the probability threshold, because churners in
this data are low-value customers on average: 48 of the 137 customers above the
threshold have a negative expected value. The contact list reports
`expected_net_value` for each customer so those can be filtered out.

**Suggested first step for the 137 listed customers**

| Suggested first step | Customers |
|---|---|
| Reactivation offer (line is non-active) | 74 |
| Resolve the open complaint before making any offer | 51 |
| Early-tenure onboarding call | 4 |
| Usage incentive (talk time bundle) | 4 |
| Usage incentive (friends-and-family plan) | 2 |
| Check network quality; acknowledge call failures | 2 |

## Limitations

- **Reasons are associations, not causes.** The listed features are what the
  model relies on. Nothing here shows that fixing a complaint or reactivating
  a line would keep the customer; the suggested steps are untested starting
  points and the mapping from feature to step was written by hand.
- **The economics are assumed.** Offer cost and save rate are placeholders and
  one save rate is applied to everyone. Net values are meaningful only once a
  business replaces them with its own figures, ideally from a controlled
  retention trial. Net value is computed from real churn outcomes but with the
  assumed average effect of the offer, not from observed responses to offers.
- **One company, one period, 2,850 customers.** The hold-out has 112 churners,
  so the scores carry sampling noise; no confidence intervals are reported.
  High scores on this data set say nothing about other customer bases.
- **Near-duplicates may remain.** Only exact duplicate rows are removed.
- **`Status` (active / non-active) is a strong predictor** and may partly
  reflect customers who had already stopped using the service before the
  label date. A business should check that each input is known at the time the
  decision is made.
- **Models are scikit-learn defaults** with no tuning and no probability
  recalibration.

## Development note

The initial version of this project was written with AI assistance (Claude, Anthropic)
in December 2026. Review the code and results before relying on them.
