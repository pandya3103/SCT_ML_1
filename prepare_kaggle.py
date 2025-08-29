from pathlib import Path
import argparse
import pandas as pd

"""
Prepare the Kaggle 'House Prices - Advanced Regression Techniques' dataset into
columns expected by train.py: sqft, bedrooms, bathrooms, price.

Mapping used:
- sqft -> GrLivArea (Above grade (ground) living area square feet)
- bedrooms -> BedroomAbvGr (Bedrooms above grade)
- bathrooms -> FullBath + 0.5 * HalfBath (full baths + half baths)
- price -> SalePrice

Input can be the competition's train.csv. Output is a clean CSV with only these
four columns and rows with missing values removed.
"""


def parse_args():
    p = argparse.ArgumentParser(description="Prepare Kaggle House Prices dataset for linear regression training")
    p.add_argument("--csv", required=True, help="Path to Kaggle train.csv (or a CSV with equivalent columns)")
    p.add_argument("--out", default="data/housing_prepared.csv", help="Output CSV path")
    return p.parse_args()


def main():
    args = parse_args()
    inp = Path(args.csv)
    if not inp.exists():
        raise FileNotFoundError(f"Input CSV not found: {inp}")

    df = pd.read_csv(inp)
    required = ["GrLivArea", "BedroomAbvGr", "FullBath", "HalfBath", "SalePrice"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}. Found columns: {list(df.columns)}")

    out_df = pd.DataFrame({
        "sqft": df["GrLivArea"],
        "bedrooms": df["BedroomAbvGr"],
        "bathrooms": df["FullBath"] + 0.5 * df["HalfBath"],
        "price": df["SalePrice"],
    })

    out_df = out_df.dropna()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_path, index=False)
    print(f"Saved prepared dataset to: {out_path.resolve()}")


if __name__ == "__main__":
    main()
