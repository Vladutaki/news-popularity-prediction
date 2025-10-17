# 🧠 Machine Learning for News Popularity Prediction

## 📘 Project Overview
This project focuses on applying **Machine Learning algorithms** to predict the popularity of online news articles.

The main goal was to build, analyze, and compare multiple predictive models for a **multi-class classification** problem, while going through a full **data science pipeline** — from exploratory data analysis to final evaluation.

---

## 🧩 Objectives
- Implement and compare multiple ML algorithms for multi-class classification.
- Explore and visualize data distributions and correlations within the News Popularity dataset.
- Handle missing values, outliers, and redundant attributes.
- Improve data quality through preprocessing, encoding, and normalization.
- Evaluate each model based on accuracy, precision, recall, and F1-score.

---

## 📊 Dataset: Online News Popularity
- **Samples:** ~39,000
- **Target Variable:** `popularity_category` (multi-class: 'Unpopular', 'Slightly Popular', 'Moderately Popular', 'Popular', 'Viral')
- **Features:** Linguistic measures, keyword statistics, sentiment scores, publishing channel, multimedia content, etc.
- **Goal:** Predict the popularity category of online news articles.

---

## ⚙️ Project Workflow

### 1. Data Understanding & Visualization
Exploratory Data Analysis (EDA) was performed to identify:
- Continuous, discrete, and ordinal features
- Missing values and outliers
- Class balance and correlations

#### Example Visualizations:
- **Boxplots** for continuous features to identify outliers.
  ![Boxplot Example](images/boxplot_np.png)

- **Histograms** for categorical attributes to analyze distributions.
  ![Histogram Example](images/histogram_np.png)

- **Class balance plots** to assess data imbalance.
  ![Class Balance](images/class_balance_np.png)

- **Correlation heatmaps** to detect redundant features.
  ![Correlation Matrix](images/correlation_matrix_np.png)

---

### 2. Data Preprocessing
Steps included:
- **Missing value imputation** using the mean (`SimpleImputer`).
- **Outlier detection and treatment** using the IQR method (with 0.1 and 0.9 quantiles).
- **Removal of redundant attributes** identified through correlation analysis.
- **Categorical feature encoding** using manual mapping and one-hot encoding (`pd.get_dummies`).
- **Standardization** of numerical features using `StandardScaler`.

Example tools used:
```python
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
import pandas as pd
```

## 🤖 Machine Learning Models

- Preprocessing
  - Missing values: mean imputation (SimpleImputer).
  - Outliers: IQR-based detection (0.1-0.9 quantiles) and mean imputation.
  - Redundant features: removed based on correlation analysis.
  - Scaling: StandardScaler on continuous features.
  - Encoding: Binary features mapped (N/Y → 0/1), ordinal features mapped numerically, and remaining categoricals one-hot encoded with `pd.get_dummies(drop_first=True)`.

- Models and key settings
  - Decision Tree (sklearn)
    - max_depth=5, min_samples_leaf=5, criterion='gini', class_weight='balanced', random_state=42
  - Random Forest (sklearn)
    - n_estimators=100, max_depth=None, min_samples_leaf=1, criterion='gini', class_weight='balanced', max_features='sqrt', random_state=42
  - Logistic Regression (custom, from scratch)
    - Note: Implemented for binary classification, adapted for multi-class by treating it as a one-vs-rest baseline.
    - Loss: Negative Log-Likelihood (binary)
    - Optimizer: batch gradient descent; learning_rate=0.01; epochs=100
    - Regularization: none
  - MLP (sklearn)
    - hidden_layer_sizes=(128, 64, 32), activation='relu', solver='adam'
    - learning_rate_init=0.001, max_iter=300, batch_size=64
    - Regularization: L2 (alpha=0.0001), early_stopping=True, random_state=42

## 📈 Model Evaluation

- Protocol
  - Train/Test splits provided by files.
  - Preprocessed features were fed to each model; results aggregated in a results DataFrame.

- Metrics
  - Accuracy, Precision, Recall, F1-score (with `average='macro'` for multi-class).
  - Confusion matrix plotted for each model.

- Curves and diagnostics
  - MLP: loss and accuracy curves tracked per epoch for both train and validation sets.

- Class imbalance
  - Handled in tree-based models using `class_weight='balanced'`.

## ✅ Conclusions

- Random Forest and MLP provided the strongest overall performance, effectively handling the high-dimensional feature space.
- The Decision Tree served as a fast, interpretable baseline but was less accurate.
- Preprocessing (imputation, outlier handling, scaling, and removing correlated features) was crucial for stabilizing training and improving metrics.
- The custom Logistic Regression implementation, while designed for binary tasks, offered a foundational understanding but was outperformed by more complex models suited for multi-class problems.
- Next steps
  - Implement a proper multi-class (softmax) logistic regression.
  - Hyperparameter tuning (GridSearchCV/RandomizedSearchCV) and K-fold cross-validation.
  - Use weighted metric averages if class imbalance remains a significant issue.
  - Advanced feature selection and engineering to potentially improve model performance further.