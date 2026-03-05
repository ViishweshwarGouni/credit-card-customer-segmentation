import os
import sys
import numpy as np
import pandas as pd
from dataclasses import dataclass
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from src.exception import CustomException
from src.logger import logger
from src.utils import save_object

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


@dataclass
class DataTransformationConfig:
    preprocessor_path: str = os.path.join(ROOT, "artifacts", "preprocessor.pkl")


class DataTransformation:
    def __init__(self):
        self.config = DataTransformationConfig()

    def get_preprocessor(self) -> Pipeline:
        return Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler",  StandardScaler()),
        ])

    def run(self, raw_path: str) -> np.ndarray:
        logger.info("=== Data Transformation started ===")
        try:
            df = pd.read_csv(raw_path)
            df.drop(columns=["CUST_ID"], errors="ignore", inplace=True)
            logger.info(f"Shape after drop: {df.shape}")

            preprocessor = self.get_preprocessor()
            X = preprocessor.fit_transform(df)

            save_object(self.config.preprocessor_path, preprocessor)
            logger.info(f"Preprocessor saved → {self.config.preprocessor_path}")
            logger.info(f"Scaled array shape: {X.shape}")
            return X, df.columns.tolist()

        except Exception as e:
            raise CustomException(e, sys)