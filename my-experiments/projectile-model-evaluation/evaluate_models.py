import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Reproducibility
np.random.seed(42)

# Generate projectile motion dataset
n_samples = 5000

velocity = np.random.uniform(5, 100, n_samples)
angle = np.random.uniform(5, 85, n_samples)

g = 9.81

range_m = (velocity**2 * np.sin(np.radians(2 * angle))) / g

data = pd.DataFrame({
    "initial_velocity": velocity,
    "launch_angle": angle,
    "range": range_m
})

X = data[["initial_velocity", "launch_angle"]]
y = data["range"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Define models
models = {
    "Linear Regression": LinearRegression(),
    "Random Forest": RandomForestRegressor(
        n_estimators=100, random_state=42
    ),
    "Gradient Boosting": GradientBoostingRegressor(
        n_estimators=100, random_state=42
    )
}

results = []

# Train and evaluate
for name, model in models.items():
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    results.append({
        "Model": name,
        "MAE": mean_absolute_error(y_test, predictions),
        "RMSE": np.sqrt(mean_squared_error(y_test, predictions)),
        "R2": r2_score(y_test, predictions)
    })

results_df = pd.DataFrame(results)
results_df.to_csv("evaluation_results.csv", index=False)

print("\nMODEL EVALUATION RESULTS")
print(results_df.to_string(index=False))
print("\nResults saved to evaluation_results.csv")
