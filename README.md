# NHANES Age Group Classification — Adult vs. Senior

Predicting whether a person is a **Senior (65+)** or **Adult** using a trimmed subset of CDC NHANES health and nutrition data.

## Problem

Binary classification task:
- `0` — Adult
- `1` — Senior (65+)

## Dataset

6,287 entries, 7 features (after dropping the identifier):

| Feature | Description |
|---|---|
| `SEQN` | Respondent ID (dropped before modeling) |
| `RIAGENDR` | Gender (1 = Male, 2 = Female) |
| `PAQ605` | Engages in moderate/vigorous physical activity weekly |
| `BMXBMI` | Body Mass Index |
| `LBXGLU` | Fasting glucose level |
| `DIQ010` | Diabetes questionnaire response |
| `LBXGLT` | Oral glucose tolerance |
| `LBXIN` | Insulin level |

## Approach

1. **Cleaning** — dropped unlabeled rows, removed an invalid placeholder response code in `PAQ605`, removed duplicates.
2. **Feature engineering** — BMI category, fasting glucose category, OGTT category, and interaction/ratio terms (BMI×glucose, glucose ratio, insulin/BMI).
3. **Preprocessing** — median imputation + scaling for numeric features; mode imputation + one-hot encoding for categoricals, via `sklearn.ColumnTransformer`.
4. **Model selection** — compared Logistic Regression, Random Forest, Gradient Boosting, and XGBoost with 5-fold cross-validation, using SMOTE to address class imbalance (~16% Senior).
5. **Threshold tuning** — optimized the decision threshold on the validation set to balance precision vs. recall.

## Results

| Model | CV F1 |
|---|---|
| Gradient Boosting | **0.418** |
| Logistic Regression | 0.417 |
| Random Forest | 0.411 |
| XGBoost | 0.382 |

Gradient Boosting was selected, but all models performed similarly — feature richness, not algorithm choice, is the main bottleneck.

| Threshold | Accuracy | Senior Recall | Senior F1 |
|---|---|---|---|
| 0.5 (default) | 0.74 | 0.40 | 0.33 |
| 0.237 (tuned) | 0.60 | 0.69 | 0.36 |

The tuned threshold trades overall accuracy for much better recall on the minority (Senior) class — pick based on what the task actually optimizes for.

## Project structure

```
.
├── senior_classifier.py   # baseline pipeline (single RandomForest + GridSearchCV)
├── best_model.py          # model comparison + SMOTE + threshold tuning
├── Train_dataset.csv
├── Test_dataset.csv
└── submission.csv         # predictions on the test set
```

## Usage

```bash
pip install pandas numpy scikit-learn imbalanced-learn xgboost
python best_model.py
```

Outputs `submission.csv` with columns `SEQN, age_group` (0 = Adult, 1 = Senior).

## Limitations / next steps

- Only 7 raw features limits the achievable ceiling — additional lab markers would likely help more than further model tuning.
- Class imbalance (~16% Senior) remains the core challenge; more advanced resampling or cost-sensitive learning could be explored further.
