
import numpy as np
import pandas as pd

rng = np.random.default_rng(42)

rows = 300

age = rng.integers(18, 75, rows)
monthly_charges = rng.uniform(30, 120, rows).round(2)
tenure = rng.integers(1, 72, rows)
contract_type = rng.choice(
    ["monthly", "annual", "two_year"],
    rows,
    p=[0.5, 0.3, 0.2]
)

# Generate a synthetic churn probability.
logit = (
    -1.5
    + 0.035 * monthly_charges
    - 0.045 * tenure
    + 0.9 * (contract_type == "monthly")
    - 0.5 * (contract_type == "two_year")
)

probability = 1 / (1 + np.exp(-logit))
churn = rng.binomial(1, probability)

df = pd.DataFrame({
    "customer_id": range(1, rows + 1),
    "age": age,
    "monthly_charges": monthly_charges,
    "tenure": tenure,
    "contract_type": contract_type,
    "churn": churn
})

# Introduce a few missing feature values.
df.loc[rng.choice(rows, 8, replace=False), "age"] = np.nan
df.loc[rng.choice(rows, 6, replace=False), "monthly_charges"] = np.nan

df.to_csv("data/customer_churn_training.csv", index=False)

print("Synthetic dataset created.")
print("Shape:", df.shape)
print("\nTarget distribution:")
print(df["churn"].value_counts())
