Machine Learning Model Evaluation: Projectile Motion

Overview

This experiment investigates the performance of different regression algorithms in predicting projectile range from initial velocity and launch angle.

It demonstrates a basic machine-learning evaluation workflow, including dataset generation, train-test splitting, model training, and performance comparison.

Dataset

A synthetic dataset of 5,000 projectile trajectories is generated using the ideal projectile range equation:

R = v² sin(2θ) / g

Where:

* R is horizontal range.
* v is initial velocity.
* θ is launch angle.
* g is gravitational acceleration (9.81 m/s²).

Models

Three regression algorithms are compared:

1. Linear Regression
2. Random Forest Regressor
3. Gradient Boosting Regressor

Evaluation Metrics

* Mean Absolute Error (MAE)
* Root Mean Squared Error (RMSE)
* Coefficient of Determination (R²)

Reproducibility

The experiment uses a fixed random seed and an 80:20 training-test split.

Run:

python evaluate_models.py

The script generates evaluation_results.csv, containing the performance metrics for each model.

Limitations

The dataset is generated from an ideal projectile-motion equation and does not account for air resistance, wind, or other environmental effects.

The experiment evaluates how different regression algorithms approximate a known physical relationship. It does not establish that machine learning is superior to the analytical physics model.

Author

Durodola Daniel
Physics Undergraduate | Computational Physics and Machine Learning
