💳 Credit Card Customer Clustering
End-to-end ML project with modular structure for unsupervised clustering of credit card customers.
📁 Project Structure
ML-PROJECT/
├── .github/workflows/file.yml       ← CI/CD pipeline
├── artifacts/                        ← Auto-generated outputs
│   ├── raw.csv
│   ├── preprocessor.pkl
│   ├── model.pkl
│   ├── labels.npy
│   └── logs/
├── notebook/data/
│   └── credit_card_data.csv          ← Raw dataset
├── src/
│   ├── components/
│   │   ├── data_ingestion.py
│   │   ├── data_transformation.py
│   │   └── model_trainer.py
│   ├── pipeline/
│   │   ├── train_pipeline.py
│   │   └── predict_pipeline.py
│   ├── exception.py
│   ├── logger.py
│   └── utils.py
├── templates/                        ← HTML templates (if needed)
├── app.py                            ← Streamlit UI
├── setup.py
└── requirements.txt

🤖 Algorithms
KMeans | Agglomerative | DBSCAN