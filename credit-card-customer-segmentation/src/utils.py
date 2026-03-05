import os
import sys
import joblib
import numpy as np
import pandas as pd
from src.exception import CustomException
from src.logger import logger


def save_object(file_path: str, obj):
    try:
        os.makedirs(os.path.dirname(file_path), exist_ok=True)
        joblib.dump(obj, file_path)
        logger.info(f"Object saved at {file_path}")
    except Exception as e:
        raise CustomException(e, sys)


def load_object(file_path: str):
    try:
        return joblib.load(file_path)
    except Exception as e:
        raise CustomException(e, sys)


def evaluate_clusters(X, labels) -> dict:
    """Return clustering evaluation metrics."""
    try:
        from sklearn.metrics import (
            silhouette_score, davies_bouldin_score, calinski_harabasz_score
        )
        valid = [l for l in set(labels) if l != -1]
        if len(valid) < 2:
            return {}
        return {
            "silhouette":         round(silhouette_score(X, labels, sample_size=3000, random_state=42), 4),
            "davies_bouldin":     round(davies_bouldin_score(X, labels), 4),
            "calinski_harabasz":  round(calinski_harabasz_score(X, labels), 2),
        }
    except Exception as e:
        raise CustomException(e, sys)