import os
import pandas as pd
from helper import load_model
from config import Config
from helper import  setup_logger, log_results

# =======================
setup_logger()

# =======================
model = load_model(Config.MODEL_PATH)

# =======================
df = pd.read_csv(Config.TEST_PATH)


if "price" in df.columns:
    X_test = df.drop("price", axis=1)
else:
    X_test = df.copy()
# =======================
X_test = pd.get_dummies(X_test, drop_first=True)
X_test = X_test.reindex(columns=model.feature_names_in_, fill_value=0)


# =======================
preds = model.predict(X_test)


# =======================
print("أول 10 توقعات للأسعار:")
print(preds[:10])

# =======================
log_results(model_name=type(model).__name__, params="N/A")

# =======================
os.makedirs("results", exist_ok=True)
output = X_test.copy()
output["predicted_price"] = preds
output.to_csv("results/predictions.csv", index=False)

print(" results/predictions.csv")
print(" logs/results.log")