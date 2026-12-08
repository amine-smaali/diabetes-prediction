# Diabetes Prediction (Pima Indians dataset)

A machine learning project that predicts whether a patient has diabetes from 8 diagnostic measurements. The focus is on doing the evaluation properly: no data leakage, cross-validation, and metrics that matter for a medical screening task.

## Dataset

`diabetes.csv` has 768 patients (all women of Pima Indian heritage, aged 21 or older) and 8 features:
Pregnancies, Glucose, BloodPressure, SkinThickness, Insulin, BMI, DiabetesPedigreeFunction, Age.
The target `Outcome` is 1 for diabetes (35% of patients) and 0 otherwise.

Source: Pima Indians Diabetes Database (National Institute of Diabetes and Digestive and Kidney Diseases).

## Method

1. **Missing values.** Zeros in Glucose, BloodPressure, SkinThickness, Insulin and BMI are impossible values, so they are treated as missing. 376 of 768 patients have at least one, and Insulin is missing for almost half of them. Dropping those rows would remove about half the data, so they are replaced by the median instead.
2. **No leakage.** Imputation and scaling sit inside a scikit-learn `Pipeline`, so they are learned from the training data only (and from the training folds only during cross-validation).
3. **Split.** Stratified 80/20 split: 614 patients for training and model selection, 154 held out for a single final test.
4. **Models.** Logistic Regression (baseline), Random Forest and SVM with RBF kernel, all with `class_weight="balanced"`. They are compared with 5-fold cross-validation on the training set, using accuracy, recall, F1 and ROC-AUC.
5. **Tuning.** A small grid search for the Random Forest and the SVM, scored by ROC-AUC on the training folds only.
6. **Final test.** The model with the best cross-validated ROC-AUC is evaluated once on the held-out patients.
7. **Interpretation.** Permutation importance on the test set.

## Results

Cross-validation on the training set (5 folds, before tuning):

| Model | Accuracy | Recall | F1 | ROC-AUC |
|---|---|---|---|---|
| Logistic Regression | 0.762 | 0.701 | 0.672 | 0.844 |
| Random Forest | 0.761 | 0.724 | 0.678 | 0.830 |
| SVM (RBF) | 0.761 | 0.762 | 0.690 | 0.837 |

After tuning, the SVM (C=1, gamma=0.01) had the best cross-validated ROC-AUC (0.849), ahead of Logistic Regression (0.844) and the tuned Random Forest (0.839). The three models are within the noise of each other, so the choice between them is not strong.

Held-out test set (154 patients), SVM:

| Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|
| 0.740 | 0.609 | 0.722 | 0.661 | 0.810 |

The model finds 39 of the 54 diabetic patients in the test set and misses 15. It also flags 25 healthy patients as diabetic.

![Confusion matrix and ROC curve](images/test_results.png)

**Feature importance.** Glucose is by far the most important feature (ROC-AUC drops by 0.14 when it is shuffled). BMI, number of pregnancies, diabetes pedigree function and age follow with much smaller effects. Insulin shows almost no importance here, which is partly because about half of its values were missing and had to be imputed.

![Permutation importance](images/feature_importance.png)

## Limitations

- The test set is small. One patient changes the accuracy by about 0.65 points, so the cross-validation numbers (about 0.76 accuracy, 0.84 ROC-AUC) are a more stable estimate than the single test score.
- The data covers one population, so the results should not be assumed to hold for other groups.
- A first version of this project reported 82% accuracy. That number came from removing every row with a missing value and testing on only 79 patients. With all patients kept and a proper pipeline, the honest estimate is lower.
- Median imputation is simple. Model-based imputation or collecting the missing measurements would likely help.
- This is a learning project and not a medical tool.

## Run it

```bash
pip install -r requirements.txt
jupyter notebook diabetes_prediction.ipynb
```

Run the cells from top to bottom. `diabetes.csv` must be in the same folder.

## Files

```
.
├── diabetes_prediction.ipynb   # full analysis with outputs
├── diabetes.csv                # dataset
├── requirements.txt
├── images/                     # result plots used in this README
└── README.md
```

## Tools

Python, pandas, NumPy, scikit-learn, Matplotlib
