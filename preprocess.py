import pandas as pd
from sklearn.preprocessing import StandardScaler
import joblib
import os
import sys

print("Loading and cleaning data...")
df = pd.read_csv("data/raw/Video Games Sales (1980-2024) - Raw.csv")

df.columns = df.columns.str.strip().str.replace(' ', '_')

target_col = next((col for col in df.columns if 'global' in col.lower() or 'total' in col.lower()), None)
if target_col is None:
    print(f"Error: Couldn't find the sales column. Columns are: {list(df.columns)}")
    sys.exit()

df = df.rename(columns={target_col: 'Global_Sales'})

year_col = next((col for col in df.columns if 'year' in col.lower() or 'date' in col.lower()), None)
if year_col:
    df[year_col] = pd.to_numeric(df[year_col], errors='coerce')
    df[year_col] = df[year_col].fillna(df[year_col].median())
    df = df.rename(columns={year_col: 'Year'}) 

words_to_drop = ['na_sales', 'eu_sales', 'jp_sales', 'other_sales', 'pal_sales', 'name', 'title', 'publisher', 'developer']
cols_to_drop = [col for col in df.columns if any(word in col.lower() for word in words_to_drop)]
df = df.drop(columns=cols_to_drop, errors='ignore')

df = df.dropna(subset=['Global_Sales'])

cat_cols = [col for col in df.columns if 'platform' in col.lower() or 'console' in col.lower() or 'genre' in col.lower()]
df = pd.get_dummies(df, columns=cat_cols, drop_first=True)

scaler = StandardScaler()
df[['Year']] = scaler.fit_transform(df[['Year']])

os.makedirs("data/processed", exist_ok=True)
os.makedirs("model", exist_ok=True)

df.to_csv("data/processed/cleaned_vgsales.csv", index=False)
joblib.dump(scaler, 'model/scaler.pkl')

print(f" Preprocessing complete! Auto-detected '{target_col}' and renamed it to 'Global_Sales'.")
