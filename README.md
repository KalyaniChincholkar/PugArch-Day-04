# Day 04 – Machine Learning

## Project: Facility Hygiene Risk Prediction

### Overview
This project focuses on building a Machine Learning model to predict hygiene risk levels in facilities using cleanliness, odor, waste, complaints, footfall, and cleaning-time data.

### Objectives
- Understand basic Machine Learning concepts.
- Perform data preprocessing.
- Train and compare two classification algorithms.
- Evaluate models using performance metrics.
- Predict hygiene risk for a new facility.

### Technologies Used
- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn
- Joblib

### Dataset Features
| Feature | Description |
|---|---|
| cleanliness_score | Cleanliness rating |
| odor_score | Odor rating |
| waste_level | Waste level (Low, Medium, High) |
| complaints | Number of complaints |
| footfall | Number of visitors |
| hours_since_cleaning | Hours since last cleaning |

The dataset contains 18 synthetic facility records.

### Data Preprocessing
- Checked missing values and duplicate records.
- Converted waste levels into numerical values:
  - Low = 1
  - Medium = 2
  - High = 3
- Created a binary risk label:
  - 0 = Low Risk
  - 1 = High Risk
- Saved the processed dataset.

### Machine Learning Models
Two classification algorithms were trained:

1. Logistic Regression
2. Decision Tree Classifier

The dataset was divided into:
- Training records: 13
- Testing records: 5

### Model Evaluation

Both models achieved the following results on the test dataset:

| Metric | Logistic Regression | Decision Tree |
|---|---:|---:|
| Accuracy | 100% | 100% |
| Precision | 100% | 100% |
| Recall | 100% | 100% |
| F1 Score | 100% | 100% |

Both models produced the confusion matrix:

```text
[[3 0]
 [0 2]]

```

### Important Note
The dataset contains only 18 synthetic records, and the risk labels were generated using predefined rules. Therefore, the 100% evaluation scores are illustrative and do not prove real-world performance.

### Sample Prediction
A new facility was tested with these details:

- Cleanliness Score: 75
- Odor Score: 4
- Waste Level: 2
- Complaints: 5
- Footfall: 250
- Hours Since Cleaning: 8

Predicted Result: LOW RISK

### Project Structure
```text
day-04/
+-- dataset/
+-- preprocessing/
+-- models/
+-- evaluation/
+-- predictions/
+-- README.md
```

### How to Run
1. Install dependencies: `pip install -r requirements.txt`
2. Preprocess: `python preprocessing/prepare_data.py`
3. Train models: `python models/train_models.py`
4. Evaluate: `python evaluation/evaluate_models.py`
5. Predict: `python predictions/predict_risk.py`
6. Generate chart: `python evaluation/create_comparison_chart.py`

### Learning Outcomes
- Learned basic Machine Learning concepts.
- Performed data preprocessing.
- Trained Logistic Regression and Decision Tree models.
- Evaluated models using classification metrics.
- Generated hygiene risk predictions.
- Created a model comparison chart.
