# Customer Churn Prediction — HCL Hackathon (Nov 2025)

This repository outlines our **planned** end-to-end machine learning pipeline for predicting customer churn, identifying the drivers behind churn, and recommending actionable solutions.  
The project is currently **under development**, and this README describes the workflow we will build and the final outputs we expect to deliver.

---

## 1. Problem Overview

Customer churn is a major challenge for subscription-based businesses. Predicting which customers are likely to leave helps companies intervene early and reduce losses.

Our goal is to design a system that predicts **who** is at risk of churning, discovers **why** churn happens using statistical methods, and recommends **what** actions can reduce churn.

---

## 2. Project Workflow

This pipeline follows a structured “Who → Why → What” approach based entirely on the flowchart and assignment requirements.

### **Phase 1: Data Preparation**
- Load and clean the dataset  
- Encode categorical features  
- Scale numerical features  
- Handle class imbalance (e.g., SMOTE)  
- Split data into Train/Test/Validation sets  

### **Phase 2: Parallel Model Training**
We will train four model families in parallel:

- Random Forest + XGBoost  
- Naive Bayes  
- Support Vector Machine  
- Multi-Layer Perceptron (MLP)

Each team member works on one model track.

### **Phase 3: Model Evaluation**
- Evaluate all models on the test set  
- Compute Accuracy, Precision, Recall, F1-score, ROC-AUC  
- Generate Confusion Matrices and ROC curves  
- Compare performance and select the best model  
- **Output:** List of at-risk customers (*Who*)  

### **Phase 4: Find “Why” (Hypothesis Testing)**
- Run T-tests, Z-tests, Chi-square tests  
- Identify statistically significant churn drivers  
- **Output:** Key churn reasons (*Why*)  

### **Phase 5: Find “What” (Recommended Actions)**
- Map churn drivers to business solutions  
- Use a local CSV mapping or an LLM call  
- **Output:** Recommended retention actions (*What*)  

A final presentation will summarize the entire process.

---

## Our Pipeline Diagram
![Our End-to-End Pipeline](pipeline.png)

---

## 3. Expected Deliverables

- Fully implemented ML pipeline  
- Model comparison and evaluation report  
- Confusion Matrices + ROC curves  
- Hypothesis testing summary  
- Top churn drivers  
- Recommendation engine output  
- Final presentation  
- Sample dataset: `customer_churn_data.csv`

---

## 4. Dataset Description

The dataset consists of ~1000 rows with columns such as:

- Age  
- Gender  
- Monthly Usage  
- Number of Transactions  
- Subscription Tier (Basic/Premium/Gold)  
- Complaints  
- Tenure  
- Churn (0/1)

These match the specification provided in the assignment sheet.

---

## 5. Technology Stack

- **Python 3.9**  
- **Pandas, NumPy** — preprocessing  
- **Scikit-learn, XGBoost** — model building  
- **SciPy** — hypothesis testing  
- **Matplotlib, Seaborn** — visualization  

---

## 6. Model Evaluation Table  
### Testing without modifying the test data
| Model                   | Accuracy (Validation) | Accuracy (Test) | ROC-AUC (Validation) | ROC-AUC (Test) |  Precision |   Recall   |  F1-Score  |
| ----------------------- | :-------------------: | :-------------: | :------------------: | :------------: | :--------: | :--------: | :--------: |
| **Random Forest**       |       **0.9933**      |    **0.9933**   |      **1.0000**      |   **1.0000**   | **0.9872** |   **1.0**  | **0.9935** |
| **XGBoost**             |       **0.9867**      |    **0.9933**   |      **0.9998**      |   **0.9996**   | **0.9747** |   **1.0**  | **0.9872** |
| **Ensemble (RF + XGB)** |         **0.9933**         |    **0.9933**   |         **1.0**        |   **1.0000**   | **0.9872** |   **1.0**  | **0.9935** |
| **Logistic Regression** |       **0.9800**      |    **0.9700**   |      **0.9900**      |   **0.9900**   | **0.9800** | **0.9600** | **0.9700** |
| **Naive Bayes**         |       **0.9000**      |    **0.8467**   |      **0.9998**      |   **0.9961**   | **0.9974** | **0.7534** | **0.8584** |
| **SVM**                 |       **0.9867**      |    **0.9733**   |      **0.9996**      |   **0.9934**   | **0.9867** | **0.9610** | **0.9737** |
| **MLP**                 |       **0.9900**      |    **0.9730**   |      **1.0000**      |   **0.9961**   | **0.9867** | **0.9610** | **0.9737** |

---

### Testing after modifying the test data
| Model                   | Accuracy (Validation) | Accuracy (Test) | ROC-AUC (Validation) | ROC-AUC (Test) | Precision | Recall | F1-Score |
| ----------------------- | :-------------------: | :-------------: | :------------------: | :------------: | :--------: | :-----: | :------: |
| **Random Forest**       |      **0.8667**       |    **0.8600**   |      **0.8858**      |   **0.8732**   | **0.8718** | **0.913** | **0.8571** |
| **XGBoost**             |      **0.8600**       |    **0.8600**   |      **0.8576**      |   **0.8692**   | **0.8608** | **0.913** | **0.8571** |
| **Ensemble (RF + XGB)** |         **0.8667**         |    **0.8600**   |         **0.8858**        |   **0.8731**   | **0.8077** | **0.913** | **0.8571** |
| **Logistic Regression** |       **0.8800**      |    **0.8400**   |      **0.8800**      |   **0.8500**   | **0.8800** | **0.8500** | **0.8700** |
| **Naive Bayes**         |       **0.7867**      |    **0.7533**   |      **0.8786**      |   **0.8549**   | **0.9486** | **0.7264** | **0.8227** |
| **SVM**                 |       **0.8533**      |    **0.8267**   |      **0.8846**      |   **0.8468**   | **0.7867** | **0.8551** | **0.8194** |
| **MLP**                 |       **0.8700**      |    **0.8400**   |      **0.8800**      |   **0.8400**   | **0.8000** | **0.8696** | **0.8330** |


**Winning Model:** To be selected after evaluation.

The Ensemble model delivers the strongest overall performance by combining the strengths of both Random Forest and XGBoost.  
Its evaluation metrics on the test set are:

- **Accuracy:** 0.86  
- **Precision:** 0.8077  
- **Recall:** 0.913  
- **F1-Score:** 0.8571  
- **ROC-AUC:** 0.8731  
- **Confusion Matrix:**  [[66 15]
                         [ 6 63]]

This model offers the best balance between precision and recall while maintaining high discrimination ability (ROC-AUC), making it the **top-performing model** among all candidates.

---
## 7. LLM-Enhanced Insights (Groq API Integration)

To improve interpretability and provide actionable business insights, the pipeline includes
an **LLM-powered explanation layer** using the Groq API.

After training the models, we perform **statistical hypothesis testing** (t-tests, chi-square,
and point-biserial correlation) on all features to identify which factors have the most
significant relationship with customer churn.

### 🔹 Step 1 — Identify Top 3 Significant Features
From the hypothesis testing results, we automatically:

1. Sort features by ascending p-value  
2. Exclude non-informative attributes (e.g., `CustomerID`)  
3. Select the **Top 3 most significant churn-driving features**  
4. Assign dynamic weights (0.50, 0.30, 0.20) based on ranking

These weighted features represent the strongest statistical signals associated with churn.

### 🔹 Step 2 — Generate Structured Reasoning
The system constructs an interpretable summary containing:

- The **feature name**  
- Its **weight**  
- Its **correlation direction** (positive → increases churn, negative → reduces churn)  
- A short analytical interpretation  

This structured reasoning acts as input for the LLM.

### 🔹 Step 3 — Groq API Call
The structured churn factors are then sent to the **Groq LLM endpoint**, where the
model generates a **business-friendly conceptual explanation** for why customers churn.

This enables:
- Clear communication of churn drivers  
- Non-technical understanding for stakeholders  
- Data-to-insight transformation in real time  

### 🔹 Benefits of LLM-Driven Insights
- Converts statistical signals into human-understandable narratives  
- Helps business teams understand *why* customers churn  
- Bridges the gap between machine learning output and practical decision-making  
- Enables scalable automated insight generation when data updates over time  

Through this integration, the system not only predicts churn but also **explains the
root causes** behind churn patterns, making the solution actionable and business-ready.


## 8. Repository Setup

```bash
git clone https://github.com/Voldie1803/HCL-hackathon-Nov2025.git
cd HCL-hackathon-Nov2025
```

## 9. Team Members

* **Kartikeya Malik**

* **Himeksh Malhotra**

* **Aditya Singh Yadav**

* **Manan Kadecha**