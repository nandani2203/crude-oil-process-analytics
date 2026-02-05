import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error
import os

DATA_PATH = "data/oil_yield_dataset.csv"
PLOTS_PATH = "results/plots/"
METRICS_PATH = "results/metrics/"


def load_data(path):
    return pd.read_csv(path)


def train_model(df):

    X = df[['gravity (API)',
            'vapour pressure (Kpa)',
            'ten percent distillation point (?C)',
            'fraction end point (?C)']]

    y = df['percentage yield']

    model = LinearRegression()
    model.fit(X, y)

    predictions = model.predict(X)

    r2 = r2_score(y, predictions)
    rmse = np.sqrt(mean_squared_error(y, predictions))

    return model, predictions, r2, rmse


def save_metrics(r2, rmse):

    os.makedirs(METRICS_PATH, exist_ok=True)

    with open(METRICS_PATH + "yield_model_metrics.txt", "w") as f:
        f.write(f"R2 Score: {r2}\n")
        f.write(f"RMSE: {rmse}\n")


def plot_results(y, predictions):

    os.makedirs(PLOTS_PATH, exist_ok=True)

    plt.figure(figsize=(8,6))
    plt.scatter(y, predictions)
    plt.xlabel("Actual Yield")
    plt.ylabel("Predicted Yield")
    plt.title("Actual vs Predicted Yield")
    plt.savefig(PLOTS_PATH + "yield_prediction_plot.png")
    plt.close()


if __name__ == "__main__":

    df = load_data(DATA_PATH)

    model, predictions, r2, rmse = train_model(df)

    print("Model Performance")
    print("------------------")
    print("R2 Score:", r2)
    print("RMSE:", rmse)

    save_metrics(r2, rmse)
    plot_results(df['percentage yield'], predictions)
