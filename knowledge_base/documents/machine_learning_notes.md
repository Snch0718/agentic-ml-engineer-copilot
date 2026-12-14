# Machine Learning Engineering Notes

## Supervised Learning

Supervised learning uses labeled training data to learn a mapping
between input features and target labels.

Classification predicts discrete categories. Examples include
spam detection, fraud detection, and customer churn prediction.

Regression predicts continuous numerical values. Examples include
house price prediction and sales forecasting.

## Random Forest

Random Forest is an ensemble learning algorithm that combines
multiple decision trees.

For classification, it aggregates predictions from individual
trees using majority voting. For regression, it typically averages
their predictions.

Random Forest can capture nonlinear relationships and is generally
more robust than a single decision tree.

## Logistic Regression

Logistic Regression is a classification algorithm that estimates
the probability of a class using a logistic function.

It is commonly used for binary classification and provides
interpretable model coefficients.

## Model Evaluation

Classification models can be evaluated using accuracy, precision,
recall, F1 score, and a confusion matrix.

For imbalanced datasets, accuracy alone can be misleading.

Regression models can be evaluated using MAE, RMSE, and R-squared.

## Data Leakage

Data leakage occurs when information unavailable at prediction time
is used during model training.

Preprocessing operations such as imputation and scaling should be
fitted only on training data. Scikit-learn pipelines help prevent
this problem.