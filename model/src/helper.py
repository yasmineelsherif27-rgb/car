import pandas as pd
import pickle

def load_data(path):
    return pd.read_csv(path)

def save_model(model, path):
    with open(path, "wb") as f:
        pickle.dump(model, f)

def load_model(path):
    with open(path, "rb") as f:
        return pickle.load(f)