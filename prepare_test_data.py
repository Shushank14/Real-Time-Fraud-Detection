from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent

DATA_PATH = ROOT / "data" / "creditcard.csv"
OUTPUT_PATH = ROOT / "data" / "test_transactions.csv"

print("Loading dataset...")

df = pd.read_csv(DATA_PATH)

X = df.drop(columns=["Class"])
y = df["Class"].astype(int)

X = X.apply(pd.to_numeric, errors="coerce")
X = X.fillna(X.median())

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

test_data = X_test.copy()

test_data.insert(0, "Transaction_ID", X_test.index)
test_data["Actual_Class"] = y_test

test_data.to_csv(OUTPUT_PATH, index=False)

print("\nTest transactions saved successfully!")
print("Total test transactions:", len(test_data))
print("Fraudulent transactions:", int(y_test.sum()))
print("Legitimate transactions:", int((y_test == 0).sum()))
print("Saved to:", OUTPUT_PATH)