import sys
import numpy as np
import pandas as pd
from src.exception import CustomException
from src.logger import logger
from src.utils import load_object


class PredictPipeline:
    def predict(self, df: pd.DataFrame) -> np.ndarray:
        try:
            logger.info("=== Predict Pipeline started ===")
            preprocessor = load_object("artifacts/preprocessor.pkl")
            model        = load_object("artifacts/model.pkl")

            X      = preprocessor.transform(df)
            labels = model.predict(X) if hasattr(model, "predict") else model.fit_predict(X)

            logger.info(f"Predicted {len(labels)} labels")
            return labels

        except Exception as e:
            raise CustomException(e, sys)