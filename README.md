# Diabetes Prediction

A small machine learning project that predicts whether a patient has diabetes based on diagnostic measurements from the Pima Indians Diabetes dataset.

## Dataset

`diabetes.csv` contains 768 patient records with 8 features:

- Pregnancies
- Glucose
- BloodPressure
- SkinThickness
- Insulin
- BMI
- DiabetesPedigreeFunction
- Age

The target column, `Outcome`, is 1 if the patient has diabetes and 0 otherwise.

## What the notebook does

`projet.ipynb` walks through the full pipeline:

1. Loads the data and plots histograms of each feature.
2. Removes rows where biologically impossible zero values appear in Glucose, BloodPressure, SkinThickness, Insulin, BMI, or Age. This drops the dataset from 768 to 392 rows.
3. Scales the features with `StandardScaler`.
4. Splits the data into training and test sets (80/20), stratified on `Outcome` to keep the same class balance in both sets.
5. Trains two classifiers and compares them:
   - Random Forest (300 trees, max depth 10)
   - SVM (RBF kernel, C=5)
6. Plots the class distribution and the Random Forest's feature importances.

## Results

| Model | Accuracy |
|---|---|
| Random Forest | 82.3% |
| SVM (RBF) | 74.7% |

Glucose level is the strongest predictor, followed by BMI and Age.

## Requirements

- Python 3.9+
- pandas
- numpy
- scikit-learn
- matplotlib
- seaborn

Install everything with:

```bash
pip install -r requirements.txt
```

## Running it

```bash
jupyter notebook projet.ipynb
```

Run the cells in order from top to bottom.
