import os
import sys
import numpy as np
from dataclasses import dataclass
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from src.exception import CustomException
from src.logger import logger
from src.utils import save_object, evaluate_clusters


@dataclass
class ModelTrainerConfig:
    model_path: str    = os.path.join("artifacts", "model.pkl")
    labels_path: str   = os.path.join("artifacts", "labels.npy")


class ModelTrainer:
    def __init__(self):
        self.config = ModelTrainerConfig()

    def run(self, X: np.ndarray, algo: str = "KMeans", n_clusters: int = 4, **kwargs):
        logger.info(f"=== Model Training started — {algo} K={n_clusters} ===")
        try:
            models = {
                "KMeans":         KMeans(n_clusters=n_clusters, random_state=42, n_init=10),
                "Agglomerative":  AgglomerativeClustering(n_clusters=n_clusters),
                "DBSCAN":         DBSCAN(eps=kwargs.get("eps", 1.5),
                                         min_samples=kwargs.get("min_samples", 5)),
            }
            model = models[algo]
            labels = model.fit_predict(X)

            metrics = evaluate_clusters(X, labels)
            logger.info(f"Metrics: {metrics}")

            save_object(self.config.model_path, model)
            np.save(self.config.labels_path, labels)
            logger.info(f"Model saved → {self.config.model_path}")

            return labels, metrics

        except Exception as e:
            raise CustomException(e, sys)