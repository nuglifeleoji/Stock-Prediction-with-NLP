# 📁 Data Directory

This directory contains the datasets used for stock price prediction and sentiment analysis.

## 📊 Dataset Overview

### Core Datasets
- **`apple_news_data.csv`** - Apple financial news articles (2024-2025)
  - Contains: Date, Abstract
  - Size: ~255 records
  - Purpose: NLP sentiment analysis

- **`apple_prices.csv`** - Apple stock price data (2024-2025)  
  - Contains: Date, OHLCV data
  - Size: ~255 records
  - Purpose: Target variable for NLP model

### Large Historical Datasets
- **`stock_prices.csv`** - Historical stock data (1990-2017)
  - Contains: Date, OHLCV, Ticker for multiple stocks
  - Size: ~2.4M records, 114MB
  - Purpose: LSTM model training data
  - **Note**: This file is excluded from Git due to size limitations

- **`SP500.csv`** - S&P 500 index data (1990-2017)
  - Contains: Date, OHLC for S&P 500 index
  - Size: ~7K records, 305KB  
  - Purpose: Market context features for LSTM model
  - **Note**: This file is excluded from Git due to size limitations

## 🔗 Data Sources

For the complete datasets, you can download from:
- **Historical Stock Data**: [Yahoo Finance](https://finance.yahoo.com/), [Alpha Vantage](https://www.alphavantage.co/)
- **News Data**: Financial news aggregators and APIs
- **Market Index Data**: [S&P 500 Historical Data](https://finance.yahoo.com/quote/%5EGSPC/history/)

## 📋 Data Format

### Stock Price Data Format
```csv
Date,Open,High,Low,Close,Volume,Ticker
1990-01-02,15.25,15.50,15.00,15.25,45000000,AAPL
```

### News Data Format  
```csv
Date,Abstract
2024-04-09,"Apple announced quarterly earnings..."
```

## 🚀 Getting Started

To use this project with your own data:

1. **Download historical stock data** in the format shown above
2. **Place files in this directory** with the correct names
3. **Run the data verification script**: `python verify_data.py`
4. **Execute the models**: `python run_all_models.py`

## ⚠️ Important Notes

- Large data files (>100MB) are excluded from Git repository
- Sample data files are included for testing and demonstration
- The project structure and code are fully functional with proper data files
- All preprocessing and feature engineering code handles the expected data formats
