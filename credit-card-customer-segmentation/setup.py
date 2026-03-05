from setuptools import setup, find_packages

setup(
    name="credit-card-clustering",
    version="1.0.0",
    author="ML Project",
    packages=find_packages(),
    install_requires=[
        "streamlit>=1.32.0",
        "pandas>=2.0.0",
        "numpy>=1.24.0",
        "scikit-learn>=1.3.0",
        "plotly>=5.14.0",
        "joblib>=1.3.0",
    ],
)