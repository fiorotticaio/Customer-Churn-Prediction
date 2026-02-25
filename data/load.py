import pandas as pd
import numpy as np
from sqlalchemy import text
from config.database import DatabaseConfig
from utils.helpers import log_execution_time


class DataLoader:
    def __init__(self):
        self.engine = DatabaseConfig.get_target_engine()

    @log_execution_time
    def create_predictions_table(self):
        create_table_query = """
        CREATE TABLE IF NOT EXISTS churn_predictions (
            codcli INTEGER PRIMARY KEY,
            nomcli VARCHAR(255),
            churn_probability FLOAT,
            churn_risk_category VARCHAR(20),
            prediction_date DATE,
            model_version VARCHAR(50),
            last_purchase_date DATE,
            recency_days INTEGER,
            total_revenue FLOAT,
            total_purchases INTEGER,
            avg_ticket FLOAT,
            cidade VARCHAR(100),
            estado VARCHAR(2),
            update_timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );

        CREATE INDEX IF NOT EXISTS idx_churn_prob ON churn_predictions(churn_probability);
        CREATE INDEX IF NOT EXISTS idx_risk_cat ON churn_predictions(churn_risk_category);
        CREATE INDEX IF NOT EXISTS idx_pred_date ON churn_predictions(prediction_date);
        """

        with self.engine.connect() as conn:
            conn.execute(text(create_table_query))
            conn.commit()

    @log_execution_time
    def load_predictions(self, predictions_df):
        conditions = [
            predictions_df['probability'] < 0.3,
            (predictions_df['probability'] >= 0.3) & (predictions_df['probability'] < 0.6),
            predictions_df['probability'] >= 0.6
        ]
        choices = ['Baixo', 'Médio', 'Alto']
        predictions_df['risk_category'] = np.select(conditions, choices, default='Médio')

        load_df = predictions_df[[
            'codcli', 'nomcli', 'probability', 'risk_category',
            'last_purchase_date', 'recency_days', 'total_revenue',
            'total_purchases', 'avg_ticket', 'cidade', 'estado'
        ]].copy()

        load_df['prediction_date'] = pd.Timestamp.now().date()
        load_df['model_version'] = 'v1.0'
        load_df['update_timestamp'] = pd.Timestamp.now()

        load_df.columns = [
            'codcli', 'nomcli', 'churn_probability', 'churn_risk_category',
            'last_purchase_date', 'recency_days', 'total_revenue',
            'total_purchases', 'avg_ticket', 'cidade', 'estado',
            'prediction_date', 'model_version', 'update_timestamp'
        ]

        with self.engine.connect() as conn:
            conn.execute(text("DELETE FROM churn_predictions"))
            conn.commit()

            for _, row in load_df.iterrows():
                upsert_query = """
                INSERT INTO churn_predictions (
                    codcli, nomcli, churn_probability, churn_risk_category,
                    prediction_date, model_version, last_purchase_date,
                    recency_days, total_revenue, total_purchases, avg_ticket,
                    cidade, estado, update_timestamp
                ) VALUES (
                    :codcli, :nomcli, :churn_probability, :churn_risk_category,
                    :prediction_date, :model_version, :last_purchase_date,
                    :recency_days, :total_revenue, :total_purchases, :avg_ticket,
                    :cidade, :estado, :update_timestamp
                )
                ON CONFLICT (codcli) DO UPDATE SET
                    churn_probability = EXCLUDED.churn_probability,
                    churn_risk_category = EXCLUDED.churn_risk_category,
                    prediction_date = EXCLUDED.prediction_date,
                    model_version = EXCLUDED.model_version,
                    last_purchase_date = EXCLUDED.last_purchase_date,
                    recency_days = EXCLUDED.recency_days,
                    total_revenue = EXCLUDED.total_revenue,
                    total_purchases = EXCLUDED.total_purchases,
                    avg_ticket = EXCLUDED.avg_ticket,
                    update_timestamp = EXCLUDED.update_timestamp
                """
                conn.execute(text(upsert_query), row.to_dict())

            conn.commit()
        return len(load_df)