# Bank Credit Risk Prediction Using Machine Learning

## Project Overview

Bank Credit Risk Prediction is a machine learning classification project
that explores how customer information can be used to assess
creditworthiness and identify potential credit default risk.

The project is based on the DataMites PR-0015 banking business case for
Bank GoodCredit. The business case defines the target variable
`Bad_label` as:

-   `0` -- Customer has good credit history.
-   `1` -- Customer has bad credit history (30 DPD+ bucket).

**Dataset clarification:** The original Bank GoodCredit customer-level
dataset was not supplied. Therefore, the UCI Statlog German Credit
dataset is used as a separate public dataset for customer-level training
and model experiments. The DataMites CSV files are used separately for
feature and rank-ordering analysis. Results from the public dataset must
not be represented as Bank GoodCredit client results.

## Project Objectives

-   Understand the banking credit-risk business problem.
-   Perform data cleaning and exploratory data analysis (EDA).
-   Examine numerical and categorical customer features.
-   Analyse the supplied feature matrix, feature gain table and
    rank-ordering data.
-   Train and compare classification algorithms on a public credit
    dataset.
-   Evaluate models using classification metrics, ROC-AUC and Gini
    coefficient.
-   Explain how predictive modelling can support credit-risk assessment.

## Datasets and Files

### Public training dataset

**UCI Statlog (German Credit Data)**

The notebook downloads this dataset from the UCI Machine Learning
Repository when executed with an internet connection. It contains 1,000
records and 20 predictor attributes. The original UCI class labels are
mapped to the project convention:

-   `0` -- Good credit.
-   `1` -- Bad credit.

### Supplied DataMites project files

-   `rank_ordering.csv` -- Rank-ordering information supplied with the
    business case.
-   `feature_matrix.csv` -- Feature matrix supplied for analysis.
-   `feature_gain_table.csv` -- Feature gain information supplied for
    feature analysis.

These files are summary/analysis inputs, not customer-level training
records.

## Tools and Technologies

-   **Language:** Python
-   **Environment:** Jupyter Notebook
-   **Data manipulation:** Pandas, NumPy
-   **Visualisation:** Matplotlib, Seaborn
-   **Machine learning:** Scikit-learn

## Project Workflow

### 1. Data loading

Load the public UCI dataset for model training and read the three
supplied DataMites CSV files for their respective analyses.

### 2. Data cleaning and preprocessing

-   Inspect data types and missing values.
-   Check and remove duplicate records where applicable.
-   Validate the binary target labels.
-   Separate numerical and categorical predictors.
-   Impute missing predictor values through preprocessing pipelines.
-   Scale numerical features and encode categorical features.
-   Fit preprocessing steps on training data to reduce data leakage.

### 3. Exploratory Data Analysis

-   Review dataset dimensions and sample records.
-   Generate descriptive statistics.
-   Examine the distribution of good and bad credit classes.
-   Visualise selected numerical feature distributions.
-   Review correlations among numerical variables.
-   Explore selected categorical variables against the target.

### 4. Feature and rank-ordering analysis

Review the supplied feature matrix, feature gain table and rank-ordering
data to understand the feature information and risk-ranking pattern
documented in the DataMites business case.

### 5. Machine learning models

The notebook includes experiments with the following classification
algorithms:

1.  Logistic Regression
2.  Decision Tree
3.  Random Forest
4.  Extra Trees
5.  Gradient Boosting
6.  AdaBoost
7.  K-Nearest Neighbours (KNN)
8.  Support Vector Machine (SVM)
9.  Gaussian Naive Bayes
10. Bagging Classifier
11. Linear Discriminant Analysis
12. Multi-Layer Perceptron (MLP)

### 6. Model evaluation

The models are compared using:

-   Accuracy
-   Precision
-   Recall
-   F1-score
-   ROC-AUC
-   Gini coefficient

The ROC curve visualises the relationship between the true-positive rate
and false-positive rate at different classification thresholds. The Gini
coefficient is calculated from ROC-AUC as:

`Gini = 2 × ROC-AUC − 1`

Model metrics should be interpreted in the context of the public UCI
dataset and its train/test split.

## Repository Structure

``` text
Bank-Credit-Risk-Prediction/
│
├── Bank_Credit_Risk_Prediction_FINAL_Submission.ipynb
├── rank_ordering.csv
├── feature_matrix.csv
├── feature_gain_table.csv
├── requirements.txt
└── README.md
```

The UCI training dataset is downloaded by the notebook and does not need
to be committed separately.

## Installation and Execution

### 1. Clone the repository

``` bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd Bank-Credit-Risk-Prediction
```

Replace `YOUR_GITHUB_REPOSITORY_URL` with the URL of your GitHub
repository.

### 2. Install dependencies

``` bash
pip install -r requirements.txt
```

If `requirements.txt` is not present, install the libraries directly:

``` bash
pip install pandas numpy matplotlib seaborn scikit-learn jupyter
```

### 3. Launch Jupyter Notebook

``` bash
jupyter notebook
```

### 4. Run the notebook

Open `Bank_Credit_Risk_Prediction_FINAL_Submission.ipynb` and execute
the cells in order. An internet connection is required for the notebook
to download the UCI dataset.

## Challenges

-   Understanding the difference between summary analysis files and
    customer-level training data.
-   Cleaning and preparing numerical and categorical variables.
-   Handling missing values and duplicate records.
-   Comparing different classification algorithms consistently.
-   Interpreting precision, recall, F1-score and ROC-AUC together.
-   Understanding ROC curves and the Gini coefficient.
-   Keeping public-dataset model results separate from the original
    business-case benchmark.

## Conclusion

This project demonstrates a machine learning workflow for credit-risk
classification using a public credit dataset. It combines data cleaning,
exploratory analysis, feature and rank-ordering review, model training
and performance evaluation. The experiments illustrate how
classification models and evaluation metrics can help assess credit-risk
patterns and support risk-analysis workflows.

The project is an educational demonstration based on the DataMites
PR-0015 business case and public UCI data. It is not a validated
production credit-scoring model and does not establish performance on
Bank GoodCredit customers.

## References

-   **UCI Machine Learning Repository:** [Statlog (German Credit
    Data)](https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data)
-   **Business case:** DataMites Project Mentoring PR-0015, Bank
    GoodCredit -- Banking Risk.
