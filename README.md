# Network Anomaly Detection using Machine Learning – Dhyani Snehal Patel

This project implements an **advanced data mining and exploration pipeline** for detecting
**network anomalies / potential intrusions** using classical and modern machine learning methods.

It is designed as a professional portfolio project for **CS 695 – Data Mining and Exploration**
and connects perfectly with **CS 645 – Computer Communications and Networks**.

---

## ✨ Key Features

- Synthetic but realistic **network traffic dataset** included in `data/network_traffic_sample.csv`
- Full **ML pipeline**:
  - Data loading & cleaning
  - Exploratory Data Analysis (via notebook)
  - Feature engineering (e.g., rate features, binary flags)
  - Train / validation split
  - Feature scaling
- **Models implemented**:
  - `IsolationForest` (unsupervised anomaly detection)
  - `LocalOutlierFactor` (density-based anomaly detection)
  - `RandomForestClassifier` (supervised baseline)
- Evaluation:
  - Accuracy, precision, recall, F1-score
  - Classification report
  - Simple anomaly ranking & preview

---

## 🧱 Project Structure

```text
network-anomaly-detection-ml/
├── main.py
├── src/
│   ├── __init__.py
│   ├── data_loader.py
│   ├── preprocessing.py
│   ├── models.py
│   ├── evaluate.py
│   └── utils.py
├── data/
│   └── network_traffic_sample.csv
├── notebooks/
│   └── 01_eda_and_modeling.ipynb  # placeholder for your Jupyter analysis
├── requirements.txt
├── .gitignore
└── README.md
```

---

## ▶ How to Run

1. (Optional) Create & activate a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate   # Linux / macOS
# .venv\Scripts\activate  # Windows
```

2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Run the main script:

```bash
python main.py
```

You will see:

- Basic dataset info
- RandomForest classification results
- IsolationForest anomaly detection summary

---

## 📓 Jupyter Notebook (EDA)

Open the placeholder notebook and build your own EDA:

```bash
jupyter notebook notebooks/01_eda_and_modeling.ipynb
```

You can:

- Plot feature distributions
- Compare class balance
- Visualize anomalies vs normal traffic

---

## 👤 Author

**Name:** Dhyani Snehal Patel  
**Course:** CS 695 – Data Mining and Exploration  
**Focus:** Data Mining, Network Security, Anomaly Detection
