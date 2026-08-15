# SECOM Wafer Fabrication — Pass/Fail Prediction & Anomaly Detection

## Problem
Predict pass/fail outcome of semiconductor wafers using ~590 sensor readings
collected during fabrication (UCI SECOM dataset, 1,567 production runs,
~7% fail rate).

## Approach
1. Cleaned 590 raw sensor features — dropped sensors missing more than 40%
   of readings and sensors with near-zero variance, keeping 432 of 590.
2. Used independent (Welch's) t-tests to rank sensors by how strongly they
   separate failed runs from passed runs.
3. Selected the top 40 most significant sensors, imputed missing values
   with the median, and standardized.
4. Trained a Logistic Regression baseline and a Random Forest classifier,
   both class-weighted to account for the ~7% fail rate. Evaluated with
   precision/recall/F1/ROC-AUC rather than accuracy, since a model that
   always predicts "pass" would already score ~93% accuracy while being
   useless.
5. Tuned the Random Forest's decision threshold using the
   precision-recall curve — its default 0.5 cutoff was too conservative
   for this imbalance and missed every fail.
6. Layered an Isolation Forest anomaly detector on the same feature set,
   flagging unusual wafers without using the label at all — mirrors real
   fab yield-monitoring workflows.

## Results

**Logistic Regression** (class-balanced)

|            | precision | recall | f1-score | support |
|------------|-----------|--------|----------|---------|
| Pass (-1)  | 0.98      | 0.75   | 0.85     | 366     |
| Fail (1)   | 0.18      | 0.77   | 0.29     | 26      |

Accuracy: 0.75

**Random Forest — default threshold (0.5)**

|            | precision | recall | f1-score | support |
|------------|-----------|--------|----------|---------|
| Pass (-1)  | 0.93      | 1.00   | 0.97     | 366     |
| Fail (1)   | 0.00      | 0.00   | 0.00     | 26      |

ROC-AUC: 0.824 — at the default cutoff the model never predicts a fail,
despite class weighting. The high ROC-AUC shows it separates the classes
well in its predicted probabilities; a fixed 0.5 threshold is simply the
wrong cutoff for a ~7% minority class.

**Random Forest — tuned threshold (0.157)**

|            | precision | recall | f1-score | support |
|------------|-----------|--------|----------|---------|
| Pass (-1)  | 0.96      | 0.94   | 0.95     | 366     |
| Fail (1)   | 0.32      | 0.38   | 0.35     | 26      |

Accuracy: 0.91

Lowering the decision threshold trades some false positives for
meaningfully better fail detection (recall 0.00 → 0.38). This is the more
honest operating point to report: in a real fab setting, missing an
actual failure is more costly than flagging a healthy wafer for a second
look. For context, published work on this exact dataset reports balanced
error rates around 33–35% — this result sits in that range, not as an
outlier.

**Top sensors most associated with failure** (lowest t-test p-values):

| sensor      | p-value   |
|-------------|-----------|
| sensor_129  | 6.84e-08  |
| sensor_59   | 2.63e-07  |
| sensor_103  | 6.06e-07  |
| sensor_28   | 1.88e-05  |
| sensor_316  | 8.28e-05  |
| sensor_125  | 8.63e-05  |
| sensor_130  | 1.35e-04  |
| sensor_122  | 1.97e-04  |

**Anomaly detection** (Isolation Forest, unsupervised, no label used)

|                      | Flagged normal | Flagged anomaly |
|----------------------|----------------|------------------|
| Actual pass (1,463)  | 1,364          | 99               |
| Actual fail (104)    | 93             | 11               |

Only 11 of 104 actual fails (~11%) were flagged as statistical outliers —
most failed wafers don't look unusual in the feature space on their own;
they fail in subtler, more correlated ways than a single-point anomaly
detector catches. That's a real, explainable limitation worth stating
plainly rather than a shortcoming to hide.

## How to run
```
pip install -r requirements.txt
python app.py
```

## Data source
McCann, M. & Johnston, A. (2008). SECOM. UCI Machine Learning Repository.
https://doi.org/10.24432/C54305
