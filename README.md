# Credit Card Fraud Detection Dashboard

## Overview

Credit Card Fraud Detection is an End-to-End Machine Learning project developed to identify fraudulent credit card transactions. The application uses a Random Forest Classifier trained on a highly imbalanced financial transaction dataset and provides predictions through an interactive Streamlit dashboard.

This project demonstrates the complete Data Science lifecycle, including data preprocessing, exploratory data analysis, feature engineering, class imbalance handling, model training, evaluation, and deployment.

---

## Project Objectives

* Detect fraudulent credit card transactions using Machine Learning.
* Handle severe class imbalance using SMOTE (Synthetic Minority Oversampling Technique).
* Compare classification models and select the best-performing model.
* Build an interactive web application using Streamlit.
* Provide real-time fraud prediction on uploaded transaction datasets.

---

## Dataset Information

Dataset: Credit Card Fraud Detection Dataset

Dataset Characteristics:

* Total Transactions: 284,807
* Features: 31
* Fraudulent Transactions: 492
* Legitimate Transactions: 284,315

Feature Description:

* Time: Seconds elapsed between each transaction and the first transaction.
* Amount: Transaction amount.
* V1–V28: PCA-transformed numerical features provided for confidentiality.
* Class:

  * 0 = Legitimate Transaction
  * 1 = Fraudulent Transaction

---

## Technologies Used

### Programming Language

* Python

### Libraries

* Pandas
* NumPy
* Scikit-Learn
* Imbalanced-Learn (SMOTE)
* Joblib
* Streamlit
* Matplotlib
* Seaborn

### Development Tools

* Jupyter Notebook
* Visual Studio Code
* GitHub
* Streamlit Community Cloud

---

## Project Workflow

### 1. Data Collection

Loaded the Credit Card Fraud Detection dataset and examined its structure, feature distribution, and target variable.

### 2. Data Cleaning

* Checked for missing values.
* Identified duplicate records.
* Removed duplicate transactions to improve data quality.

### 3. Exploratory Data Analysis (EDA)

Performed detailed analysis including:

* Class distribution visualization
* Fraud percentage analysis
* Transaction amount distribution
* Correlation analysis
* Outlier examination

### 4. Feature Engineering

* Standardized Time and Amount features.
* Created:

  * scaled_amount
  * scaled_time

### 5. Handling Class Imbalance

The dataset was highly imbalanced.

Before SMOTE:

* Legitimate Transactions: 283,253
* Fraudulent Transactions: 473

Applied SMOTE to generate synthetic fraud samples and create a balanced training dataset.

After SMOTE:

* Legitimate Transactions: 283,253
* Fraudulent Transactions: 283,253

### 6. Model Training

The following algorithms were evaluated:

* Logistic Regression
* Random Forest Classifier

Random Forest achieved superior performance and was selected as the final model.

### 7. Model Evaluation

Evaluation Metrics:

* Accuracy
* Precision
* Recall
* F1 Score
* ROC-AUC Score
* Confusion Matrix

### 8. Deployment

The final model was deployed using Streamlit to provide a user-friendly fraud detection dashboard.

---

## Application Features

* Upload transaction dataset (.csv)
* Automatic preprocessing of uploaded data
* Fraud prediction using trained model
* Transaction summary statistics
* Fraudulent transaction count
* Legitimate transaction count
* Download prediction results as CSV

---

## Project Structure

```text
Credit_Card_Fraud_Detection/

│
├── model/
│   └── fraud_model.pkl
│
├── app.py
│
├── requirements.txt
│
├── README.md
│
└── screenshots/
```

---

## Installation

Clone the repository:

```bash
git clone https://github.com/your-username/credit-card-fraud-detection.git
```

Move into the project directory:

```bash
cd credit-card-fraud-detection
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the application:

```bash
streamlit run app.py
```

---

## Future Enhancements

* XGBoost implementation
* Real-time API integration
* Batch transaction processing
* Interactive visual analytics
* Cloud deployment using AWS or Azure
* Model monitoring and retraining pipeline

---

## Learning Outcomes

Through this project, the following skills were developed:

* Data Cleaning and Preprocessing
* Exploratory Data Analysis
* Feature Engineering
* Handling Imbalanced Data
* Machine Learning Model Development
* Model Evaluation
* Streamlit Deployment
* GitHub Project Management

---

## Author

Yug Bhatt

B.Tech Artificial Intelligence & Machine Learning

Synent Technologies Summer Internship 2026

---

## License

This project is developed for educational and internship purposes.
