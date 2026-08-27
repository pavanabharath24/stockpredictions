# Stock Return Predictor

This is a Machine Learning project that predicts the **weekly percentage returns** of stocks (specifically optimized for Tata Motors - `TTM`) using data from the AlphaVantage API. 

Unlike traditional price-prediction models which suffer from non-stationary data drift, this model focuses purely on directional returns and is evaluated using quantitative finance metrics like the Information Coefficient (IC) and Directional Accuracy.

## Features
* **AlphaVantage API Integration:** Automatically fetches 20+ years of historical weekly stock data.
* **XGBoost Regressor:** Utilizes Extreme Gradient Boosting for sequential error-correction learning.
* **Financial Feature Engineering:**
  * Lagged Returns (Past 1-5 weeks)
  * RSI (Relative Strength Index - 14 weeks)
  * Volume Momentum (5-week vs 10-week moving averages)
  * Volatility (4-week standard deviation)
  * MACD Histogram (Trend momentum)
* **Strict Temporal Splitting:** Prevents Data Leakage by strictly training on the oldest 80% of data and testing on the newest 20% without shuffling.
* **Live Prediction:** Isolates the most recent (current) week's data to predict the unseen future return.

## Evaluation Metrics
The model is graded using:
1. **R-Squared ($R^2$)**: Variance explained.
2. **Directional Accuracy**: Percentage of correct UP/DOWN trend predictions.
3. **Information Coefficient (IC)**: Spearman Rank Correlation of predictions vs reality.

## Setup & Usage
1. Install requirements:
   ```bash
   pip install pandas numpy matplotlib requests xgboost scikit-learn scipy
   ```
2. Get a free API Key from [AlphaVantage](https://www.alphavantage.co/).
3. Open `main.py` and replace the `API_KEY` variable with your own key.
4. Run the script:
   ```bash
   python main.py
   ```

## Example Output
The script generates a test-set evaluation chart (`prediction_plot.png`) and outputs the live prediction for the upcoming week in the console.
