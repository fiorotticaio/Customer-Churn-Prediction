import time
import pickle
import torch
from functools import wraps

def log_execution_time(func):
    @wraps(func)
    def wrapper(*args, **kwargs):
        start = time.time()
        result = func(*args, **kwargs)
        end = time.time()
        return result
    return wrapper

def save_model(model, filepath):
    if isinstance(model, torch.nn.Module):
        torch.save(model.state_dict(), filepath)
    else:
        with open(filepath, 'wb') as f:
            pickle.dump(model, f)
    print(f"Model saved to {filepath}")

def load_model(model_class, filepath, input_size=None, device='cpu'):
    if filepath.endswith('.pth'):
        model = model_class(input_size).to(device)
        model.load_state_dict(torch.load(filepath, map_location=device))
        model.eval()
        return model
    else:
        with open(filepath, 'rb') as f:
            return pickle.load(f)

def get_feature_columns():
    return [
        'recency_days',
        'total_purchases',
        'total_invoices',
        'avg_purchase_interval',
        'total_revenue',
        'avg_ticket',
        'max_ticket',
        'total_products',
        'unique_products',
        'unique_families',
        'recent_purchases',
        'recent_ratio',
        'is_company'
    ] + [f'state_{state}' for state in ['SP', 'RJ', 'MG', 'RS', 'PR', 'SC', 'BA', 'ES']]