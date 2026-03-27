import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error

from helper import load_data, save_model, setup_logger, log_results
from config import Config
from preprocessing import CarPreprocessing

# =======================
setup_logger()

# =======================
df = load_data(Config.TRAIN_PATH)

# =======================
preprocessor = CarPreprocessing()
df = preprocessor.fit_transform(df)

# =======================
X = df.drop("Price", axis=1)
y = df["Price"]

X_train, X_val, y_train, y_val = train_test_split(
    X,
    y,
    test_size=Config.TEST_SIZE,
    random_state=Config.RANDOM_STATE
)

# =======================
models = {
    "LinearRegression": LinearRegression(),
    "DecisionTree": DecisionTreeRegressor(),
    "RandomForest": RandomForestRegressor()
}

best_model = None
best_rmse = float("inf")

# =======================
for name, model in models.items():
    model.fit(X_train, y_train)

    preds = model.predict(X_val)

    rmse = np.sqrt(mean_squared_error(y_val, preds))

    print(f"{name} RMSE: {rmse}")

    log_results(name, model.get_params(), rmse)

    if rmse < best_rmse:
        best_rmse = rmse
        best_model = model

# =======================
save_model(best_model, Config.MODEL_PATH)

print("✅ Best model saved successfully!")