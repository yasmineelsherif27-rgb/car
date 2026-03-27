import logging
import os
import pandas as pd
import joblib

os.makedirs("logs", exist_ok=True)

def setup_logger():
    logging.basicConfig(
        filename="logs/results.log",
        level=logging.INFO,
        format="%(asctime)s - %(message)s"
    )

def load_data(path):
    return pd.read_csv(path)

def save_model(model, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    joblib.dump(model, path)

def log_results(model_name, params, error=None):
    logging.info(f"Model: {model_name}")
    logging.info(f"Params: {params}")
    if error is not None:
        logging.info(f"Error: {error}")
    logging.info("-" * 40)