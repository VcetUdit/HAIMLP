# Lightweight Healthcare Data EDA
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Generate synthetic dataset
np.random.seed(42)
n = 1000
df = pd.DataFrame({
    'age': np.clip(np.random.normal(45, 15, n).astype(int), 18, 90),
    'gender': np.random.choice(['Male', 'Female'], n, p=[0.48, 0.52]),
    'bmi': np.random.normal(25, 5, n),
    'systolic_bp': np.random.normal(120, 15, n),
    'diastolic_bp': np.random.normal(80, 10, n),
    'cholesterol': np.random.normal(200, 40, n),
    'glucose': np.random.normal(90, 20, n),
    'smoking': np.random.choice(['Yes', 'No'], n, p=[0.3, 0.7]),
    'diagnosis': np.random.choice(['Healthy', 'Diabetes', 'Hypertension', 'Heart Disease'], n, p=[0.5, 0.2, 0.2, 0.1]),
    'visits': np.random.poisson(2, n),
    'treatment_cost': np.random.gamma(2, 1000, n)
})

# Basic Info
print("="*40)
print("Healthcare Data EDA Summary")
print("="*40)
print(df.describe(include='all').T)
print("\nMissing Values:\n", df.isna().sum())
print("\nDuplicates:", df.duplicated().sum())

# Distribution plots
num_cols = ['age', 'bmi', 'systolic_bp', 'diastolic_bp', 'cholesterol', 'glucose', 'treatment_cost']
df[num_cols].hist(figsize=(12, 8), bins=20, color='skyblue', edgecolor='black')
plt.suptitle("Distributions of Health Metrics", fontsize=14)
plt.tight_layout()
plt.show()

# Boxplots for outlier check
df[num_cols].plot(kind='box', subplots=True, layout=(3,3), figsize=(12,8), patch_artist=True)
plt.suptitle("Boxplots - Outlier Detection", fontsize=14)
plt.tight_layout()
plt.show()

# Correlation Heatmap (using only Matplotlib)
corr = df[num_cols].corr()
plt.figure(figsize=(8,6))
plt.imshow(corr, cmap='coolwarm', interpolation='nearest')
plt.title("Correlation Heatmap", fontsize=14)
plt.xticks(range(len(corr.columns)), corr.columns, rotation=45)
plt.yticks(range(len(corr.columns)), corr.columns)
plt.colorbar(label='Correlation Coefficient')
plt.tight_layout()
plt.show()

# Simple bivariate scatter plots
fig, axes = plt.subplots(2, 2, figsize=(10, 8))
pairs = [('age', 'cholesterol'), ('bmi', 'systolic_bp'), ('age', 'treatment_cost'), ('visits', 'treatment_cost')]
for ax, (x, y) in zip(axes.flat, pairs):
    ax.scatter(df[x], df[y], alpha=0.5, color='teal')
    ax.set_title(f'{x} vs {y}')
    ax.set_xlabel(x)
    ax.set_ylabel(y)
plt.tight_layout()
plt.show()
