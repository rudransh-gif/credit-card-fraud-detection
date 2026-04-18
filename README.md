# 💳 Credit Card Fraud Detection

## 🚀 Overview
This project builds a machine learning model to detect fraudulent credit card transactions.

The main challenge in this problem is **class imbalance**, where fraudulent transactions are extremely rare compared to normal ones.
---
## 🧠 Approach
- Data preprocessing and cleaning  
- Feature encoding using one-hot encoding  
- Handling class imbalance using **SMOTE**  
- Model training using **Random Forest Classifier**  
- Threshold tuning to improve fraud detection (recall)
---
## 📊 Results
- **Accuracy:** 98%  
- **Fraud Recall:** 78%  
- Successfully detects majority of fraudulent transactions  
---
## ⚠️ Key Insight
In fraud detection, **recall is more important than accuracy** because missing fraudulent transactions can lead to financial loss.
---
## 📂 Dataset
The dataset is not included in this repository due to size limitations.

You can download it from Kaggle:  
https://www.kaggle.com/datasets/kartik2112/fraud-detection  

After downloading, place the following files in the project folder:
- `fraudTrain.csv`
- `fraudTest.csv`
---
## 🛠 Tech Stack
- Python  
- Pandas  
- Scikit-learn  
- Imbalanced-learn  
---
## ▶️ How to Run
1. Download the dataset from the link above  
2. Place CSV files in the project folder  
3. Run:
```bash
python main.py
