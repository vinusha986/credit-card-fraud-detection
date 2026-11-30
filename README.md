# Credit Card Fraud Detection Intelligence Platform

An end-to-end Machine Learning and Risk Analytics web application built with **Python**, **Scikit-learn**, **Pandas**, **SQLite**, and **Streamlit** for real-time credit card fraud detection, batch CSV scoring, transaction investigation, case management, and explainable AI insights.

---

## Author & Institute Details

- **Submitted By:** Golla Vinusha
- **College:** Dr. K.V. Subba Reddy Institute of Technology
- **Internship Institute:** Shyam Technologies, Hyderabad
- **Project Type:** Internship Capstone Project (Machine Learning & Fraud Risk Analytics)

---

## Project Overview

This project provides a complete workflow for credit card fraud risk detection, investigation, and model evaluation:
- **Executive Overview:** Displays high-level fraud KPIs, transaction summaries, and overall model performance metrics from `models/summary.json` and `reports/metrics.json`.
- **Single Transaction Scoring:** Evaluates individual credit card transactions in real time using the trained fraud detection engine (`fraud_engine.py`).
- **Batch Fraud Analysis:** Supports bulk transaction CSV uploads (`200MB` per file) for automated batch fraud scoring and risk classification.
- **Transaction Investigation & Case Management:** Tracks flagged transactions, investigation workflows, and audit trails using a structured relational database (`transactions`, `investigation_cases`, and `audit_logs` tables in `database.py`).
- **Explainable AI & Model Benchmarking:** Compares evaluated models (`reports/model_comparison.csv`, `reports/all_model_metrics.json`) and surfaces key risk drivers behind fraud predictions.

> **Dataset Note:** Due to GitHub file size limits, the full `creditcard.csv` dataset is excluded via `.gitignore`. The deployed application runs inference directly using the pre-trained model artifact (`models/fraud_model.joblib`) and sample dashboard data (`models/dashboard_sample.csv`). Place `creditcard.csv` in the project root directory to retrain the model locally via `train_model.py`.

---

## Project Structure

```text
creadit-card-faurd-detection/
├── data/                        # Raw dataset directory (add creditcard.csv locally)
├── models/
│   ├── fraud_model.joblib       # Trained fraud detection model artifact
│   ├── dashboard_sample.csv     # Sample transaction data for dashboard views
│   ├── metrics.json             # Model evaluation metrics
│   ├── model_info.json          # Model metadata and configuration
│   └── summary.json             # Executive overview summary statistics
├── reports/
│   ├── all_model_metrics.json   # Detailed metrics across evaluated models
│   ├── dashboard_sample.csv     # Sample reporting dataset
│   ├── metrics.json             # Summary performance metrics
│   └── model_comparison.csv     # Side-by-side model comparison table
├── app.py                       # Multi-page Streamlit application
├── database.py                  # Database schema setup (transactions, investigation_cases, audit_logs)
├── fraud_engine.py              # Fraud scoring and inference engine
├── train_model.py               # Model training and evaluation pipeline
├── requirements.txt             # Python dependencies
└── README.md                    # Project documentation