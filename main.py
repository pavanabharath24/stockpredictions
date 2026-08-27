import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import warnings
import requests
import xgboost as xgb
from sklearn.metrics import r2_score
import scipy.stats as stats

# Ignore warnings as requested
warnings.filterwarnings('ignore')

def fetch_data(symbol, api_key):
    """Fetches weekly time series data from AlphaVantage."""
    url = f'https://www.alphavantage.co/query?function=TIME_SERIES_WEEKLY&symbol={symbol}&apikey={api_key}'
    r = requests.get(url)
    data = r.json()
    
    if 'Weekly Time Series' not in data:
        if 'Information' in data:
             raise ValueError(f"API Rate limit or issue: {data['Information']}")
        else:
             raise ValueError(f"Error fetching data. Check symbol and API key. Response: {data}")
    
    df = pd.DataFrame.from_dict(data['Weekly Time Series'], orient='index')
    df.index = pd.to_datetime(df.index)
    df.sort_index(inplace=True) # Sort oldest to newest
    df = df.astype(float)
    df.columns = ['open', 'high', 'low', 'close', 'volume']
    return df

def calculate_rsi(data, periods=14):
    """Calculates Relative Strength Index."""
    delta = data.diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=periods).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=periods).mean()
    rs = gain / loss
    return 100 - (100 / (1 + rs))

def calculate_macd(data, slow=26, fast=12, signal=9):
    """Calculates MACD and MACD Histogram."""
    exp1 = data.ewm(span=fast, adjust=False).mean()
    exp2 = data.ewm(span=slow, adjust=False).mean()
    macd = exp1 - exp2
    signal_line = macd.ewm(span=signal, adjust=False).mean()
    macd_hist = macd - signal_line
    return macd_hist

def feature_engineering(df):
    """Generates ML features and target variable."""
    # We want to predict returns, not price
    df['return'] = df['close'].pct_change()
    
    # TARGET: Next week's return (shifted back by 1 so it aligns with current week's features)
    df['target_next_week_return'] = df['return'].shift(-1)
    
    # FEATURES
    # 1. Lagged returns (past 5 weeks)
    for i in range(1, 6):
        df[f'lag_return_{i}'] = df['return'].shift(i)
        
    # 2. RSI (14 weeks standard)
    df['rsi_14'] = calculate_rsi(df['close'], periods=14)
    
    # 3. Volume Momentum (Past 5 weeks vs Past 10 weeks)
    df['vol_5w_ma'] = df['volume'].rolling(window=5).mean()
    df['vol_10w_ma'] = df['volume'].rolling(window=10).mean()
    df['volume_momentum_5_10'] = df['vol_5w_ma'] / df['vol_10w_ma']
    
    # 4. Volatility (4-week standard deviation of returns)
    df['volatility_4w'] = df['return'].rolling(window=4).std()
    
    # 5. MACD Histogram (Momentum trend)
    df['macd_hist'] = calculate_macd(df['close'])
    
    # We remove df.dropna() from here so the main function can capture 
    # the very last row (the current week) to predict the future.
    
    return df

def evaluate_model(y_true, y_pred, dataset_name="Test"):
    """Evaluates the model using R-squared, Directional Accuracy, and Information Coefficient."""
    # 1. R-Squared
    r2 = r2_score(y_true, y_pred)
    
    # 2. Directional Accuracy (Did we predict the correct sign?)
    # Exclude exact zeros to avoid division issues, though rare in continuous returns
    direction_true = np.sign(y_true)
    direction_pred = np.sign(y_pred)
    directional_accuracy = np.mean(direction_true == direction_pred)
    
    # 3. Information Coefficient (IC) - Spearman rank correlation
    ic, p_value = stats.spearmanr(y_pred, y_true)
    
    print(f"\n--- {dataset_name} Performance ---")
    print(f"R-Squared:            {r2:.4f}")
    print(f"Directional Accuracy: {directional_accuracy:.2%}")
    print(f"Information Coeff:    {ic:.4f} (p-value: {p_value:.4f})")
    
    return r2, directional_accuracy, ic

def main():
    # --- CONFIGURATION ---
    # Replace 'demo' with your actual AlphaVantage API Key. 
    # The 'demo' key only works reliably for 'IBM'.
    API_KEY = 'DHTBTZE1W7NNWS75' 
    SYMBOL = 'TTM' 
    
    print(f"Fetching AlphaVantage data for {SYMBOL}...")
    try:
        df = fetch_data(SYMBOL, API_KEY)
        print(f"Successfully loaded {len(df)} weeks of data.")
    except Exception as e:
        print(e)
        return
        
    print("Engineering features...")
    df = feature_engineering(df)
    
    # Define features (Automatically picks up new ones)
    feature_cols = [col for col in df.columns if col.startswith('lag_return') or col.startswith('rsi') or col.startswith('volume_momentum') or col.startswith('volatility') or col.startswith('macd')]
    print(f"Features used: {feature_cols}")
    
    # --- ISOLATE LIVE DATA FOR NEXT WEEK'S PREDICTION ---
    # The very last row in our dataset is the current ongoing week.
    # It has all the technical features, but its 'target_next_week_return' is NaN because the future hasn't happened yet!
    live_features = df[feature_cols].iloc[-1:]
    latest_date = df.index[-1].strftime('%Y-%m-%d')
    
    # Now we drop all rows with NaNs to create our clean historical dataset for training/testing
    df_clean = df.dropna()
    
    X = df_clean[feature_cols]
    y = df_clean['target_next_week_return']
    
    # --- TRAIN / TEST SPLIT ---
    # IMPORTANT: Never shuffle time series data!
    split_idx = int(len(df_clean) * 0.8)
    
    X_train = X.iloc[:split_idx]
    y_train = y.iloc[:split_idx]
    
    X_test = X.iloc[split_idx:]
    y_test = y.iloc[split_idx:]
    
    print(f"Oldest 80% (Train): {len(X_train)} weeks")
    print(f"Newest 20% (Test):  {len(X_test)} weeks")
    
    # --- MODELING ---
    # XGBoost builds trees sequentially to correct prior errors.
    model = xgb.XGBRegressor(
        n_estimators=200, 
        learning_rate=0.05, 
        max_depth=4, 
        random_state=42, 
        subsample=0.8,
        colsample_bytree=0.8
    )
    model.fit(X_train, y_train)
    
    # --- HISTORICAL EVALUATION ---
    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)
    
    evaluate_model(y_train, y_train_pred, "Training Data")
    evaluate_model(y_test, y_test_pred, "Testing Data")
    
    # --- LIVE PREDICTION FOR NEXT WEEK ---
    future_prediction = model.predict(live_features)[0]
    
    print("\n" + "="*40)
    print(" 🚀 LIVE PREDICTION FOR NEXT WEEK 🚀")
    print("="*40)
    print(f"Based on historical data up to: {latest_date}")
    print(f"The model predicts Tata Motors (TTM) will see a return of:")
    
    if future_prediction > 0:
        print(f"📈  +{future_prediction:.2%} (UP)")
    else:
        print(f"📉  {future_prediction:.2%} (DOWN)")
    print("="*40 + "\n")
    
    # --- VISUALIZATION ---
    plt.figure(figsize=(14, 7))
    plt.plot(y_test.index, y_test, label='Actual Returns', color='blue', alpha=0.6, linewidth=1.5)
    plt.plot(y_test.index, y_test_pred, label='Predicted Returns', color='red', alpha=0.8, linewidth=1.5)
    plt.axhline(0, color='black', linestyle='--', alpha=0.3) # 0 return line
    plt.title(f"{SYMBOL} Next Week Return Prediction (Test Set)")
    plt.xlabel('Date')
    plt.ylabel('Weekly Return (%)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    plot_path = '03_stock_predictions.png'
    plt.savefig(plot_path)
    print(f"\nSaved historical prediction plot to {plot_path}")

if __name__ == '__main__':
    main()
