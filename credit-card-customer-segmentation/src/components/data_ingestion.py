import os
import sys
import pandas as pd
from dataclasses import dataclass
from src.exception import CustomException
from src.logger import logger

# Absolute root of the project
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


@dataclass
class DataIngestionConfig:
    raw_data_path:   str = os.path.join(ROOT, "artifacts", "raw.csv")
    train_data_path: str = os.path.join(ROOT, "artifacts", "train.csv")
    test_data_path:  str = os.path.join(ROOT, "artifacts", "test.csv")


class DataIngestion:
    def __init__(self):
        self.config = DataIngestionConfig()

    def run(self) -> str:
        logger.info("=== Data Ingestion started ===")
        try:
            src = os.path.join(ROOT, "notebook", "data", "credit_card_data.csv")
            df  = pd.read_csv(src)
            logger.info(f"Dataset loaded: {df.shape}")

            os.makedirs(os.path.join(ROOT, "artifacts"), exist_ok=True)
            df.to_csv(self.config.raw_data_path, index=False)

            from sklearn.model_selection import train_test_split
            train, test = train_test_split(df, test_size=0.2, random_state=42)
            train.to_csv(self.config.train_data_path, index=False)
            test.to_csv(self.config.test_data_path,   index=False)

            logger.info(f"Raw saved → {self.config.raw_data_path}")
            return self.config.raw_data_path

        except Exception as e:
            raise CustomException(e, sys)
