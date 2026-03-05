import sys
from src.exception import CustomException
from src.logger import logger
from src.components.data_ingestion import DataIngestion
from src.components.data_transformation import DataTransformation
from src.components.model_trainer import ModelTrainer


class TrainPipeline:
    def run(self, algo="KMeans", n_clusters=4, **kwargs):
        try:
            logger.info("======= Training Pipeline Start =======")

            raw_path = DataIngestion().run()
            X, cols  = DataTransformation().run(raw_path)
            labels, metrics = ModelTrainer().run(X, algo, n_clusters, **kwargs)

            logger.info(f"Training complete. Metrics: {metrics}")
            logger.info("======= Training Pipeline End =======")
            return labels, metrics, cols

        except Exception as e:
            raise CustomException(e, sys)


if __name__ == "__main__":
    labels, metrics, cols = TrainPipeline().run()
    print("Metrics:", metrics)