"""Evaluation metrics for models."""
import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

def calculate_metrics(y_true, y_pred):
    """Returns a dict of standard regression metrics."""
    return {
        'rmse': float(np.sqrt(mean_squared_error(y_true, y_pred))),
        'mae': float(mean_absolute_error(y_true, y_pred)),
        'r2': float(r2_score(y_true, y_pred))
    }

def calculate_category_accuracy(y_true, y_pred, aqi_mapper):
    """Calculates the percentage of times the AQI category was predicted exactly right."""
    true_cats = [aqi_mapper(val)[0] for val in y_true] # Assuming mapper returns (category, aqi)
    pred_cats = [aqi_mapper(val)[0] for val in y_pred]
    
    correct = sum(1 for t, p in zip(true_cats, pred_cats) if t == p)
    return correct / len(true_cats)