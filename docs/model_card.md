# FraudShield — Model Card

> Values below are measured on the synthetic held-out test set
> (artifacts/model_evaluation/metrics.json).

## Model details

| | |
| --- | --- |
| Model name | FraudShield fraud classifier |
| Version / image tag | `local build (untagged)` |
| Author | Egglisten Samuel |
| Licence | MIT |
| Model type | `Logistic Regression (class_weight=balanced)` |
| Training pipeline | `PYTHONPATH=src python -m fraudshield.pipeline.training_pipeline` |
| Artifacts | `artifacts/model.joblib`, `artifacts/preprocessor.joblib`, `artifacts/model_evaluation/metrics.json` |
| Training data | Synthetic transactions, ~0.8% fraud — see [data_card.md](data_card.md). Seed/config: `seed 42, config/params.yaml` |
| Decision threshold | `0.470` (see threshold rationale below) |
| MLflow run | `not tracked in local run (MLflow optional/guarded)` |

## Intended use

- **Primary use:** demonstrate an end-to-end MLOps workflow — synthetic
  data generation, validation, feature engineering, training, evaluation,
  FastAPI serving (`POST /predict`, `POST /predict/batch`), Prometheus/
  Grafana monitoring, Docker/Kubernetes deployment and CI/CD.
- **Intended users:** the author, reviewers and learners evaluating the
  engineering, not fraud-operations teams.
- **Out of scope:** scoring real transactions; blocking, flagging or
  pricing anything for real customers; use as evidence of real-world
  fraud-detection performance; any automated decision about a real
  person.

## Performance (held-out test set, natural ~0.8% fraud rate)

Source: `artifacts/model_evaluation/metrics.json` from run
`not tracked in local run (MLflow optional/guarded)`. Test-set size: `18,000` rows,
`154` fraudulent.

| Metric | Value |
| --- | --- |
| PR-AUC (average precision) | `0.6252` |
| ROC-AUC | `0.9768` |
| Precision @ threshold `0.470` | `0.117` |
| Recall @ threshold `0.470` | `0.922` |
| F1 @ threshold `0.470` | `0.208` |
| Accuracy (reported for completeness; ~99.2% is achievable by predicting "legitimate" always) | `0.9387` |
| Confusion matrix @ threshold | TP `142` · FP `1072` · TN `16774` · FN `12` |

**How to read these:** with ~0.8% positives, PR-AUC and the
precision/recall pair at the operating threshold are the meaningful
numbers; ROC-AUC and accuracy flatter imbalanced problems. All values
describe performance on synthetic data from the same generator as the
training data — they estimate "did the model learn the generator", not
real-world fraud performance.

## Threshold & cost rationale

The API returns a fraud probability; a threshold converts it into a
fraud/legitimate decision. The threshold is a **business decision, not
a statistical default** — 0.5 has no special status here:

- A **false negative** (missed fraud) costs the transaction amount plus
  chargeback/operations costs.
- A **false positive** (blocked legitimate transaction) costs the sale,
  customer friction, support contacts and churn risk — and at a ~0.8%
  base rate, even a small false-positive rate flags more legitimate
  transactions than fraudulent ones, so precision collapses quickly as
  the threshold drops.
- The chosen threshold `0.470` was selected by
  `minimising expected cost on validation data` (e.g. maximising F1 on validation
  data, or minimising expected cost with FN:FP cost ratio
  `FN:FP = 50:1`).
- In a real deployment the threshold would be set with fraud-operations
  and product owners from an explicit cost model, reviewed as fraud
  patterns and review-team capacity change, and possibly tiered
  (allow / review / block) instead of binary. None of that exists here;
  treat the threshold as a demonstration parameter.
- Changing the threshold changes the predicted-fraud rate immediately —
  watch the Grafana fraud-rate panel after any change, and record the
  change in `config/` through code review like any other change.

## Limitations

- **Synthetic data only.** The model has learned the generator's
  distributional shifts (amount, hour, velocity, country mismatch,
  etc.). Real fraud is adversarial, adaptive and partly novel by
  design; this model would not be expected to detect it.
- **No drift handling.** No retraining schedule, drift detection or
  delayed-label evaluation is implemented; the monitoring stack shows
  proxy signals (fraud rate, mean score) only.
- **No calibration guarantee.** Predicted probabilities are ranking
  scores unless calibration was explicitly fitted and measured
  (`not calibrated; Brier score 0.0427 on test`); do not interpret them as
  true fraud probabilities for financial calculations.
- **Cold start / new users:** velocity and rolling features are weak or
  undefined for brand-new accounts (`account_age_days` small); behaviour
  there is whatever the generator produced, not a considered policy.
- **Single model, single threshold:** no ensembling across fraud types,
  no per-segment thresholds, no human-review queue integration.
- **Reproducibility boundary:** metrics are only comparable across runs
  with the same seed, config and data; changing any of them invalidates
  direct comparison.

## Fairness & ethics

- The training data is synthetic and contains no demographic or
  protected attributes, so **no fairness claim can be made or measured**
  for this model. Absence of protected attributes in synthetic data
  says nothing about fairness on real data, where proxies (geography,
  device, merchant mix, account age) can encode protected
  characteristics.
- Features such as `country_mismatch` and `device_type` are legitimate
  fraud signals in the abstract but can act as proxies for nationality
  or income in real deployments; using them on real customers would
  require a fairness analysis this project does not perform.
- False positives in real fraud systems deny people access to their own
  money; any real adaptation would need human review, appeal routes,
  and monitoring of false-positive rates across customer segments.
- This model must not be presented — in a portfolio, interview or
  otherwise — as validated on real fraud. Always state that the data
  and metrics are synthetic.

## Maintenance

- Retrain: `make train` (or `dvc repro`); new artifacts land in
  `artifacts/` and new metrics in
  `artifacts/model_evaluation/metrics.json`.
- Every Docker image retrains at build time and carries its own
  `metrics.json`; quote metrics from the image you are describing.
- After retraining, update this card's placeholders from the new
  `metrics.json` and record the MLflow run ID and image tag above.
