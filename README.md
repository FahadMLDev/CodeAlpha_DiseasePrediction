# CodeAlpha Disease Prediction from Medical Data

A machine learning system that predicts whether a tumor is malignant or benign from patient cell measurements. Built for the **CodeAlpha Machine Learning Internship (Task 4)**.

## Objective
Predict the presence of a disease from structured medical data using classification algorithms, with a focus on **recall**, because missing a sick patient is the most costly mistake in medical screening.

## Dataset
**Breast Cancer Wisconsin (Diagnostic)**, from the UCI Machine Learning Repository, loaded through `sklearn.datasets`.
- 569 patients and 30 numeric features computed from cell nucleus images (radius, texture, perimeter, area, smoothness, concavity, and others)
- Two classes: **malignant** (the disease, 37.3% of patients) and **benign** (62.7%)
- No manual download needed

The label is flipped so that **1 = malignant**. That makes the disease the positive class, so recall measures how many sick patients the model catches.

## Approach
1. **Split:** 80% training and 20% testing (114 test patients), stratified to keep the class ratio.
2. **Pipelines:** each model uses median imputation and standard scaling inside a scikit-learn `Pipeline`, so no information from the test set leaks into training.
3. **Models:** Support Vector Machine (SVM), Logistic Regression, Random Forest, and XGBoost, with balanced class weights where supported.
4. **Cross-validation:** 5-fold stratified cross-validation on the training set for a more reliable comparison than one split.
5. **Evaluation:** Accuracy, Precision, Recall, F1-score, ROC-AUC, confusion matrix, and ROC curves on the held-out test set.
6. **Tuning:** `GridSearchCV` on the Random Forest, optimizing for recall.
7. **Interpretation:** feature importance from the Random Forest.

## Results

### 5-fold cross-validation (ROC-AUC, training set)
| Model | Mean ROC-AUC |
|---|---|
| SVM | 0.995 |
| Logistic Regression | 0.995 |
| XGBoost | 0.994 |
| Random Forest | 0.990 |

### Test-set performance
| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| **SVM** | **0.982** | 0.976 | **0.976** | **0.976** | 0.995 |
| Logistic Regression | 0.974 | 0.976 | 0.952 | 0.964 | 0.995 |
| Random Forest | 0.974 | 1.000 | 0.929 | 0.963 | 0.998 |
| XGBoost | 0.965 | 1.000 | 0.905 | 0.950 | 0.994 |

**Best model:** SVM, chosen by recall first and then ROC-AUC. It caught 41 of the 42 malignant cases in the test set, with only 1 missed case (false negative) and 1 false alarm (false positive) out of 114 patients.

**Tuned Random Forest** (best parameters: 400 trees, no depth limit, minimum leaf size 1): Accuracy 0.974, Recall 0.929, ROC-AUC 0.997.

### Confusion matrix
![Confusion matrix](confusion_matrix.png)

### ROC curves
![ROC curves](roc_curves.png)

### Feature importance
![Feature importance](feature_importance.png)

## Key Insights
- All four models reach **96 to 98% accuracy and ROC-AUC above 0.99**. This dataset is well-separated, so strong scores are expected.
- **Recall matters more than accuracy here.** Random Forest and XGBoost have perfect precision but lower recall (0.929 and 0.905), meaning they miss more malignant cases. The SVM gives the best balance and the highest recall.
- The most important features according to the Random Forest are **worst perimeter**, **worst area**, and **mean concave points**. In short, the size and shape irregularity of the cell nuclei are the strongest signals of malignancy.
- Hyperparameter tuning did not beat the SVM, which shows that a well-scaled simple model can match a complex one on clean tabular data.
- This is a learning project and not a medical device. Real clinical use would need larger and more varied data, external validation, and expert review.

## Project Structure
```
CodeAlpha_DiseasePrediction/
├── disease_prediction.py   # full pipeline: load, compare, tune, evaluate, plot
├── confusion_matrix.png
├── roc_curves.png
├── feature_importance.png
├── requirements.txt
└── README.md
```

## How to Run
1. Install the libraries:
   ```
   pip install -r requirements.txt
   ```
2. Run:
   ```
   python disease_prediction.py
   ```

The script finishes in under a minute and saves the three plots. To use the Pima Diabetes or Heart Disease dataset instead, place the CSV in the project folder and change `DATASET`, `CSV_PATH`, and `TARGET` at the top of the script.

## Requirements
```
numpy
pandas
scikit-learn
xgboost
matplotlib
seaborn
```

## Future Improvements
- Repeat the experiment on the Pima Diabetes and Heart Disease datasets
- Choose the decision threshold to reach a target recall instead of the default 0.5
- Add model explainability with SHAP values
- Wrap the best model in a Streamlit app where a user enters measurements and sees a prediction

## Author
**Muhammad Fahadd**, Machine Learning Intern at CodeAlpha(https://www.codealpha.tech)
https://www.linkedin.com/in/muhammad-fahad-analyst/
