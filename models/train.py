import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, precision_recall_curve, f1_score
from models.churn_model import ChurnPredictor, EarlyStopping
from utils.helpers import log_execution_time, save_model, load_model
import os


class ModelTrainer:
    def __init__(self, model_save_path='models/saved/'):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model_save_path = model_save_path
        os.makedirs(model_save_path, exist_ok=True)

    def prepare_data(self, df, feature_columns, target_column='churned'):
        numeric_features = df[feature_columns].select_dtypes(include=[np.number]).columns.tolist()

        X = df[numeric_features].values
        y = df[target_column].values.astype(np.float32)

        X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

        self.scaler = StandardScaler()
        X_scaled = self.scaler.fit_transform(X)

        X_train, X_temp, y_train, y_temp = train_test_split(
            X_scaled, y, test_size=0.3, random_state=42, stratify=y
        )
        X_val, X_test, y_val, y_test = train_test_split(
            X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp
        )

        return {
            'X_train': X_train, 'y_train': y_train,
            'X_val': X_val, 'y_val': y_val,
            'X_test': X_test, 'y_test': y_test,
            'feature_names': numeric_features,
            'original_df': df
        }

    def create_dataloaders(self, X_train, y_train, X_val, y_val, batch_size=32):
        train_dataset = TensorDataset(
            torch.FloatTensor(X_train),
            torch.FloatTensor(y_train).unsqueeze(1)
        )
        val_dataset = TensorDataset(
            torch.FloatTensor(X_val),
            torch.FloatTensor(y_val).unsqueeze(1)
        )

        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

        return train_loader, val_loader

    @log_execution_time
    def train_model(self, train_loader, val_loader, input_size, epochs=100, learning_rate=0.001):
        model = ChurnPredictor(input_size).to(self.device)

        criterion = nn.BCELoss()

        optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-4)

        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=0.5, patience=5
        )

        early_stopping = EarlyStopping(patience=10)

        train_losses = []
        val_losses = []

        for epoch in range(epochs):
            model.train()
            train_loss = 0
            for batch_X, batch_y in train_loader:
                batch_X, batch_y = batch_X.to(self.device), batch_y.to(self.device)

                optimizer.zero_grad()
                outputs = model(batch_X)
                loss = criterion(outputs, batch_y)
                loss.backward()

                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

                optimizer.step()
                train_loss += loss.item()

            avg_train_loss = train_loss / len(train_loader)
            train_losses.append(avg_train_loss)

            # Validação
            model.eval()
            val_loss = 0
            with torch.no_grad():
                for batch_X, batch_y in val_loader:
                    batch_X, batch_y = batch_X.to(self.device), batch_y.to(self.device)
                    outputs = model(batch_X)
                    loss = criterion(outputs, batch_y)
                    val_loss += loss.item()

            avg_val_loss = val_loss / len(val_loader)
            val_losses.append(avg_val_loss)

            scheduler.step(avg_val_loss)

            early_stopping(avg_val_loss)
            if early_stopping.early_stop:
                break

        return model, train_losses, val_losses

    @log_execution_time
    def evaluate_model(self, model, X_test, y_test):
        model.eval()
        with torch.no_grad():
            X_test_tensor = torch.FloatTensor(X_test).to(self.device)
            predictions = model(X_test_tensor).cpu().numpy().flatten()

        predicted_classes = (predictions >= 0.5).astype(int)

        accuracy = np.mean(predicted_classes == y_test)

        try:
            auc_roc = roc_auc_score(y_test, predictions)
        except:
            auc_roc = 0.5

        f1 = f1_score(y_test, predicted_classes, zero_division=0)

        precisions, recalls, thresholds = precision_recall_curve(y_test, predictions)
        f1_scores = 2 * (precisions[:-1] * recalls[:-1]) / (precisions[:-1] + recalls[:-1] + 1e-10)
        best_threshold = thresholds[np.argmax(f1_scores)] if len(thresholds) > 0 else 0.5

        metrics = {
            'accuracy': accuracy,
            'auc_roc': auc_roc,
            'f1_score': f1,
            'best_threshold': best_threshold,
            'predictions': predictions,
            'true_values': y_test
        }

        return metrics

    def run_training_pipeline(self, df, feature_columns, target_column='churned'):
        data = self.prepare_data(df, feature_columns, target_column)

        train_loader, val_loader = self.create_dataloaders(
            data['X_train'], data['y_train'],
            data['X_val'], data['y_val']
        )

        input_size = data['X_train'].shape[1]
        model, train_losses, val_losses = self.train_model(
            train_loader, val_loader, input_size
        )

        metrics = self.evaluate_model(model, data['X_test'], data['y_test'])

        save_model(model, f"{self.model_save_path}/churn_model.pth")
        save_model(self.scaler, f"{self.model_save_path}/scaler.pkl")

        return model, data, metrics