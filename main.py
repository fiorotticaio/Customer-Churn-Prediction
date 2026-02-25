import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import torch

from data.extract import DataExtractor
from data.transform import DataTransformer
from data.load import DataLoader
from models.train import ModelTrainer
from models.churn_model import ChurnPredictor
from utils.helpers import get_feature_columns, load_model, log_execution_time

class ChurnPipeline:
    def __init__(self, mode='predict'):
        self.mode = mode
        self.extractor = DataExtractor()
        self.transformer = DataTransformer()
        self.loader = DataLoader()
        self.trainer = ModelTrainer()
        self.feature_columns = get_feature_columns()
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    @log_execution_time
    def run(self):
        print(f"Starting pipeline in mode: {self.mode}\n")

        end_date = datetime.now().date()
        start_date = end_date - timedelta(days=730)

        print("Extracting sales data from source...")
        df_sales = self.extractor.extract_sales_data(start_date, end_date)
        print(f"Extracted {len(df_sales)} sales records\n")

        print("Creating features...")
        features_df = self.transformer.prepare_features_for_model(df_sales)
        print(f"Features created for {len(features_df)} customers\n")

        if self.mode == 'train':
            print("Training churn model...")
            model, data, metrics = self.trainer.run_training_pipeline(
                features_df,
                self.feature_columns
            )

            print("\n=== Model Metrics ===")
            print(f"Accuracy: {metrics['accuracy']:.3f}")
            print(f"AUC-ROC: {metrics['auc_roc']:.3f}")
            print(f"F1-Score: {metrics['f1_score']:.3f}")
            print(f"Best threshold: {metrics['best_threshold']:.3f}")

        else:
            print("Loading trained model...")
            model = load_model(
                ChurnPredictor,
                'models/saved/churn_model.pth',
                input_size=len(self.feature_columns),
                device=self.device
            )
            scaler = load_model(None, 'models/saved/scaler.pkl')

            print("Generating predictions...")
            X = features_df[self.feature_columns].select_dtypes(include=[np.number]).values
            X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
            X_scaled = scaler.transform(X)

            model.eval()
            with torch.no_grad():
                X_tensor = torch.FloatTensor(X_scaled).to(self.device)
                probabilities = model(X_tensor).cpu().numpy().flatten()

            predictions_df = features_df[['codcli']].copy()
            predictions_df['probability'] = probabilities
            predictions_df['nomcli'] = features_df.get('nomcli', 'Desconhecido')
            predictions_df['last_purchase_date'] = pd.to_datetime('now') - pd.to_timedelta(features_df['recency_days'], unit='D')
            predictions_df['recency_days'] = features_df['recency_days']
            predictions_df['total_revenue'] = features_df['total_revenue']
            predictions_df['total_purchases'] = features_df['total_purchases']
            predictions_df['avg_ticket'] = features_df['avg_ticket']
            predictions_df['cidade'] = features_df.get('cidcli', 'Desconhecido')
            predictions_df['estado'] = features_df.get('sigufs', 'Desconhecido')

            print("Loading predictions into target database...")
            self.loader.create_predictions_table()
            rows_loaded = self.loader.load_predictions(predictions_df)

            print(f"\n=== Pipeline Finished ===")
            print(f"Predictions generated for {rows_loaded} customers")

def main():
    import sys

    mode = 'predict'
    if len(sys.argv) > 1 and sys.argv[1] == 'train':
        mode = 'train'

    pipeline = ChurnPipeline(mode=mode)
    pipeline.run()

if __name__ == "__main__":
    main()