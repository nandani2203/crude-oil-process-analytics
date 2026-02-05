from src.yield_prediction import load_data, train_model

df = load_data("data/oil_dataset.csv")
model, r2, rmse = train_model(df)

print("Yield Prediction Results")
print("-----------------------")
print("R2:", r2)
print("RMSE:", rmse)
