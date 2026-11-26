"""Exploratory data analysis and saved charts."""
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

ROOT = Path(__file__).resolve().parent
df = pd.read_csv(ROOT / "data" / "house_price_prediction_dataset.csv")
out = ROOT / "reports"
out.mkdir(exist_ok=True)

print("Shape:", df.shape)
print("\nData types:\n", df.dtypes)
print("\nMissing values:\n", df.isna().sum())
print("\nDuplicate rows:", df.duplicated().sum())
print("\nNumerical summary:\n", df.describe())

sns.set_theme()
plt.figure(figsize=(8, 5))
sns.histplot(df["price_lakhs"], kde=True)
plt.title("House Price Distribution")
plt.xlabel("Price (lakhs)")
plt.tight_layout()
plt.savefig(out / "price_distribution.png", dpi=150)
plt.close()

plt.figure(figsize=(8, 5))
sns.boxplot(x=df["price_lakhs"])
plt.title("House Price Boxplot")
plt.tight_layout()
plt.savefig(out / "price_boxplot.png", dpi=150)
plt.close()

plt.figure(figsize=(9, 6))
sns.scatterplot(data=df, x="area_sqft", y="price_lakhs", hue="city", alpha=0.7)
plt.title("Area vs House Price")
plt.tight_layout()
plt.savefig(out / "area_vs_price.png", dpi=150)
plt.close()

numeric = df.select_dtypes(include="number")
plt.figure(figsize=(10, 7))
sns.heatmap(numeric.corr(), annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Numeric Feature Correlation")
plt.tight_layout()
plt.savefig(out / "correlation_heatmap.png", dpi=150)
plt.close()

print(f"\nCharts saved in: {out}")
