from __future__ import annotations
import argparse
import json
from pathlib import Path
from typing import List, Tuple
import matplotlib.pyplot as plt
import seaborn as sns

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split


def load_kaggle_data(csv_path: Path) -> Tuple[pd.DataFrame, pd.Series]:
    """Load and preprocess the Kaggle House Prices dataset."""
    df = pd.read_csv(csv_path)
    
    # Basic preprocessing
    df = df[['GrLivArea', 'BedroomAbvGr', 'FullBath', 'HalfBath', 'SalePrice']].copy()
    df = df.rename(columns={
        'GrLivArea': 'sqft',
        'BedroomAbvGr': 'bedrooms',
        'SalePrice': 'price'
    })
    
    # Combine full and half baths
    df['bathrooms'] = df['FullBath'] + 0.5 * df['HalfBath']
    df = df[['sqft', 'bedrooms', 'bathrooms', 'price']].dropna()
    
    # Remove extreme outliers (top 1% of prices and sqft)
    df = df[
        (df['price'] < df['price'].quantile(0.99)) &
        (df['sqft'] < df['sqft'].quantile(0.99))
    ]
    
    X = df[['sqft', 'bedrooms', 'bathrooms']]
    y = df['price']
    
    return X, y


def plot_feature_importance(X: pd.DataFrame, model: LinearRegression):
    """Plot feature importance based on model coefficients."""
    plt.figure(figsize=(10, 5))
    coefs = pd.DataFrame(
        model.coef_,
        index=X.columns,
        columns=['Coefficient']
    ).sort_values('Coefficient', ascending=False)
    
    sns.barplot(x=coefs.index, y=coefs['Coefficient'])
    plt.title('Feature Importance (Linear Regression Coefficients)')
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig('feature_importance.png')
    print("\nSaved feature importance plot to: feature_importance.png")


def plot_predictions(y_true: np.ndarray, y_pred: np.ndarray):
    """Plot actual vs predicted values."""
    plt.figure(figsize=(8, 8))
    plt.scatter(y_true, y_pred, alpha=0.5)
    plt.plot([y_true.min(), y_true.max()], [y_true.min(), y_true.max()], 'r--')
    plt.xlabel('Actual Price ($)')
    plt.ylabel('Predicted Price ($)')
    plt.title('Actual vs Predicted House Prices')
    plt.grid(True)
    plt.tight_layout()
    plt.savefig('predictions_plot.png')
    print("Saved predictions plot to: predictions_plot.png")


def main():
    parser = argparse.ArgumentParser(description='Train a Linear Regression model on the Kaggle House Prices dataset')
    parser.add_argument('--csv', type=str, required=True, help='Path to the Kaggle train.csv file')
    parser.add_argument('--test-size', type=float, default=0.2, help='Test set size (default: 0.2)')
    parser.add_argument('--random-state', type=int, default=42, help='Random seed (default: 42)')
    parser.add_argument('--model-out', type=str, default='house_price_model.joblib', 
                        help='Output path for the trained model (default: house_price_model.joblib)')
    
    args = parser.parse_args()
    
    print(f"Loading data from {args.csv}...")
    try:
        X, y = load_kaggle_data(Path(args.csv))
        print(f"\nLoaded {len(X)} samples with {X.shape[1]} features")
        print("\nFirst few rows of preprocessed data:")
        print(pd.concat([X, y], axis=1).head())
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=args.test_size, random_state=args.random_state
        )
        
        # Train model
        print("\nTraining model...")
        model = LinearRegression()
        model.fit(X_train, y_train)
        
        # Evaluate
        y_pred = model.predict(X_test)
        mae = mean_absolute_error(y_test, y_pred)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        r2 = r2_score(y_test, y_pred)
        
        print("\n" + "="*50)
        print("MODEL EVALUATION")
        print("="*50)
        print(f"Mean Absolute Error: ${mae:,.2f}")
        print(f"Root Mean Squared Error: ${rmse:,.2f}")
        print(f"R² Score: {r2:.4f}")
        
        print("\n" + "="*50)
        print("MODEL COEFFICIENTS")
        print("="*50)
        for feature, coef in zip(X.columns, model.coef_):
            print(f"{feature}: {coef:,.2f}")
        print(f"Intercept: ${model.intercept_:,.2f}")
        
        # Save model
        model_data = {
            'model': model,
            'feature_names': X.columns.tolist(),
            'target_name': 'price',
            'metrics': {
                'mae': mae,
                'rmse': rmse,
                'r2': r2
            }
        }
        joblib.dump(model_data, args.model_out)
        print(f"\nModel saved to: {args.model_out}")
        
        # Generate and save plots
        plot_feature_importance(X, model)
        plot_predictions(y_test, y_pred)
        
    except Exception as e:
        print(f"\nError: {str(e)}")
        print("\nMake sure you have provided the correct path to the Kaggle train.csv file.")
        print("You can download the dataset from: https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques/data")
        return


if __name__ == "__main__":
    main()
