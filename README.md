# Smart Irrigation Prediction

Predicts whether a field needs **Low**, **Medium** or **High** irrigation from soil, weather and
crop-management measurements, using Decision Tree, Random Forest and SVM classifiers.

SDD-UBIDS | Computer Science | Machine Learning project

## Contents

| File / folder | Description |
|---|---|
| `smart_irrigation_analysis.py` | Full pipeline: EDA, label audit, tuning, evaluation, figures |
| `irrigation_prediction.csv` | Dataset (10,000 records, 19 inputs + target `Irrigation_Need`) |
| `requirements.txt` | Python packages |
| `figures/` | Charts used in the report and slides |
| `results/` | Metrics (CSV/JSON), classification reports, confusion matrices, permutation importance |

## How to run

```bash
pip install -r requirements.txt
python smart_irrigation_analysis.py            # uses ./irrigation_prediction.csv
# or: python smart_irrigation_analysis.py path/to/irrigation_prediction.csv
```

Runtime is about four minutes. A fixed seed (42) makes the results reproducible.
Tested with Python 3.12, scikit-learn 1.9, pandas 3.0, matplotlib 3.11.

## Method in brief

- Stratified 80/20 split (8,000 train / 2,000 test).
- Preprocessing inside a scikit-learn `Pipeline` (median impute + scale; most-frequent impute + one-hot).
- `GridSearchCV`, 5-fold stratified CV, scoring = macro-F1, on the training set only.
- Three feature sets: all 19, six rule-relevant, four weather/soil.
- Metrics: accuracy, precision, recall, F1, macro-F1, confusion matrices, permutation importance.

## Headline results (all 19 features, tuned, test set)

| Model | Accuracy | Macro-F1 | High-class recall |
|---|---|---|---|
| Decision Tree | 99.65% | 0.988 | 94.0% |
| Random Forest | 99.35% | 0.981 | 92.5% |
| SVM | 86.55% | 0.768 | 58.2% |
| Majority baseline | 58.65% | 0.247 | 0.0% |

Using only the four weather/soil features, accuracy drops to 67-70%.

## Important note on the labels

A weighted six-condition score reproduces all 10,000 labels exactly (soil moisture < 25: +2,
rainfall < 300 mm: +2, stage Flowering/Vegetative: +2, temperature > 30 C: +1, wind > 10 km/h: +1,
no mulching: +1; Low 0-3, Medium 4-6, High 7-9). The models therefore learn this rule; the scores do
not prove real-world field performance.

## Dataset source

Miah, A., "Irrigation Water Requirement Prediction Dataset", Kaggle,
https://www.kaggle.com/datasets/miadul/irrigation-water-requirement-prediction-dataset
