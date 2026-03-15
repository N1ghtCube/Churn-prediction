# Customer Churn Prediction
A machine learning pipeline built for a binary classification competition, predicting customer churn from a telecom dataset with an imbalanced target variable (~20% churn rate), optimised for AUC-ROC.
Overview
The notebook covers the full ML workflow — from exploratory data analysis to model tuning and final submission — with separate feature engineering strategies for linear and complex models.
# Workflow
# 1. Exploratory Data Analysis

Distribution plots and train/test similarity checks for categorical and continuous features
Correlation heatmap and scatter plots to identify linear relationships between continuous variables

# 2. Feature Engineering

Linear models: tenure segments (tenure_is_new, tenure_is_maxed), spending tiers (is_base_plan, is_high_spender), interaction terms (tenure_X_mCharges, new_and_expensive, etc.), and removal of low-correlation features
Complex models: raw dummy-encoded features without additional engineering

# 3. Modelling

Evaluated 4 models with 5-fold stratified cross-validation: Logistic Regression, LDA, Gradient Boosting, XGBoost
Tuned Logistic Regression with GridSearchCV and XGBoost with RandomizedSearchCV, both optimising for AUC-ROC
Selected tuned XGBoost as the final model

# Tech Stack

Language: Python
Libraries: Pandas, Scikit-learn, XGBoost, Seaborn, Matplotlib, tqdm
