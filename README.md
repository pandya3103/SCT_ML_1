# 🏠 House Price Prediction using Linear Regression

A machine learning project that predicts house prices based on key property features using Linear Regression.

## 📋 Project Overview
This project implements a Linear Regression model to predict house prices using features like square footage, number of bedrooms, and bathrooms. The model is trained on the [Kaggle House Prices](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques/data) dataset and includes data preprocessing, model training, evaluation, and visualization components.

## 🛠️ Features
- Data preprocessing and cleaning
- Feature engineering
- Linear Regression model implementation
- Model evaluation metrics (MAE, RMSE, R²)
- Feature importance analysis
- Data visualization

## 📊 Results
- R² Score: 0.57
- Mean Absolute Error: $33,138
- Root Mean Squared Error: $43,199

## 🚀 Getting Started

### Prerequisites
- Python 3.8+
- pip (Python package manager)

### Installation
1. Clone the repository
   ```bash
   git clone https://github.com/yourusername/house-price-prediction.git
   cd house-price-prediction
   ```

2. Create and activate a virtual environment (recommended):
   ```bash
   # Windows
   python -m venv venv
   .\venv\Scripts\activate
   
   # macOS/Linux
   python3 -m venv venv
   source venv/bin/activate
   ```

3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## 🏃‍♂️ How to Run

1. Download the dataset from [Kaggle](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques/data) and place `train.csv` in the project directory

2. Run the training script:
   ```bash
   python train.py --csv "train.csv"
   ```

3. The script will:
   - Train the model
   - Display evaluation metrics
   - Save the trained model as `house_price_model.joblib`
   - Generate visualization files:
     - `feature_importance.png`
     - `predictions_plot.png`

## 📂 Project Structure
- `train.py` - Main training script
- `requirements.txt` - Project dependencies
- `house_price_model.joblib` - Trained model
- `*.png` - Visualization outputs

## 📝 License
This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🤝 Contributing
Contributions are welcome! Please feel free to submit a Pull Request.

## 📚 Resources
- [Kaggle House Prices Competition](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques)

## 💡 Using the Saved Model

Here's how to load and use the trained model for predictions:

```python
import joblib
import pandas as pd

# Load the model
model_data = joblib.load("house_price_model.joblib")
model = model_data["model"]
feature_names = model_data["feature_names"]

# Create a sample house for prediction
sample_house = pd.DataFrame([{
    feature_names[0]: 1500,  # sqft
    feature_names[1]: 3,     # bedrooms
    feature_names[2]: 2      # bathrooms
}])

# Make prediction
predicted_price = model.predict(sample_house)
print(f"Predicted price: ${predicted_price[0]:,.2f}")
```
