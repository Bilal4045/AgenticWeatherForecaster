import pandas as pd
from Backfill import load_clean

pd.set_option("display.max_columns", None, "display.width", 200)

df = pd.read_parquet("data/clean_islamabad.parquet")        # follows the CITY set in backfill.py

print("SHAPE:", df.shape)
print("\nFIRST 5 ROWS")
print(df.head())
print("\nLAST 5 ROWS")
print(df.tail())
print("\nCOLUMNS AND TYPES")
print(df.dtypes)
print("\nDATE RANGE:", df.index.min(), "->", df.index.max())
print("\nMISSING VALUES:", int(df.isna().sum().sum()))
print("\nSUMMARY")
print(df.describe().T.round(2))