
import numpy as np
import pandas as pd

# Reproducibility
rng = np.random.default_rng(seed=42)

# Generate customer information
n_samples = 1000

tenure_months = rng.integers(1, 73, n_samples)
monthly_charges = rng.uniform(20, 120, n_samples).round(2)
support_calls = rng.integers(0, 11, n_samples)
contract_months = rng.choice([1, 12, 24], n_samples)

# Generate churn probability
churn_score = (
    -0.04 * tenure_months
    + 0.025 * monthly_charges
    + 0.25 * support_calls
    - 0.04 * contract_months
)

churn_probability = 1 / (1 + np.exp(-churn_score))

# Generate target variable
churn = rng.binomial(1, churn_probability)

# Create DataFrame
df = pd.DataFrame({
    "tenure_months": tenure_months,
    "monthly_charges": monthly_charges,
    "support_calls": support_calls,
    "contract_months": contract_months,
    "churn": churn
})

# Save dataset
df.to_csv("data/customer_churn.csv", index=False)

print(df.head())
print("\nDataset shape:", df.shape)
print("\nChurn distribution:")
print(df["churn"].value_counts())
