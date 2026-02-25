# Customer Churn Prediction with PyTorch

End-to-end ML pipeline that predicts customer churn for a company.

## Architecture
`SAP (PostgreSQL) → Python ETL → PyTorch Model → Data Warehouse → BI Dashboard`

## Quick Start

```bash
# Install
pip install -r requirements.txt

# Configure .env with your database credentials

# Train model
python main.py train

# Run predictions
python main.py
```

## Tech Stack

Python • PyTorch • PostgreSQL • Pandas • Scikit-learn

## Features Engineered

- RFM (Recency, Frequency, Monetary)
- Seasonality patterns
- Geographic data

## BI Output

Table churn_predictions with probability scores and risk categories.