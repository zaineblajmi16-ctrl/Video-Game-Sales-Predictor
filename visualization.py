import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

df = pd.read_csv("data/processed/cleaned_vgsales.csv")

numeric_df = df.select_dtypes(include=['float64', 'int64', 'bool'])

cols_to_plot = numeric_df.columns[:15] 

print("Generating Heatmap... almost there!")

plt.figure(figsize=(12, 8))
sns.heatmap(numeric_df[cols_to_plot].corr(), annot=True, cmap='coolwarm', fmt=".2f")
plt.title("Feature Correlation: Identifying Sales Drivers")
plt.tight_layout()

plt.show()