
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

# 1. Load dataset
df = pd.read_csv("EV_dataset.csv")
df.columns = df.columns.str.strip()

# 2. Clean string columns
for col in df.select_dtypes(include=["object", "str"]).columns:
    df[col] = df[col].str.strip()

# 3. Convert FastCharge_KmH to numeric
df["FastCharge_KmH"] = pd.to_numeric(
    df["FastCharge_KmH"].replace("-", np.nan),
    errors="coerce"
)

# 4. One-Hot Encoding
categorical_cols = [
    "Brand", "RapidCharge", "PowerTrain",
    "PlugType", "BodyStyle", "Segment"
]

df = pd.get_dummies(
    df,
    columns=categorical_cols,
    dtype=int
)

# 5. Features and target
X = df.drop(columns=["Range_Km", "Model"])
y = df["Range_Km"]

# 6. Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

# 7. Handle missing values
imputer = SimpleImputer(strategy="median")

X_train = imputer.fit_transform(X_train)
X_test = imputer.transform(X_test)

# 8. Create Random Forest model
model = RandomForestRegressor(
    n_estimators=100,
    max_depth=10,
    min_samples_split=2,
    min_samples_leaf=2,
    random_state=42,
    n_jobs=1
)

# 9. Train model
model.fit(X_train, y_train)

# 10. Make predictions
y_pred = model.predict(X_test)

# 11. Evaluate model
print("\n----- MODEL EVALUATION -----")
print("R2 Score:", r2_score(y_test, y_pred))
print("MAE:", mean_absolute_error(y_test, y_pred))
print("RMSE:", np.sqrt(mean_squared_error(y_test, y_pred)))

# 12. Actual vs Predicted
results = pd.DataFrame({
    "Actual Range (Km)": y_test.to_numpy(),
    "Predicted Range (Km)": np.round(y_pred, 2)
})

results["Absolute Error (Km)"] = np.round(
    np.abs(
        results["Actual Range (Km)"]
        - results["Predicted Range (Km)"]
    ),
    2
)

print("\n----- ACTUAL VS PREDICTED -----")
print(results.to_string(index=False))
