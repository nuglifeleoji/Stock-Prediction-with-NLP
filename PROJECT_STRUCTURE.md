# 📁 Project Structure Documentation

## Overview
This document provides a comprehensive overview of all files and directories in the Stock Closing Price Prediction project, explaining their purpose, functionality, and relationships.

---

## 🏗️ Directory Structure

```
Stock_Closing_Price_Prediction/
├── 📊 Core Notebooks
│   ├── Stock_Closing_Price_Prediction.ipynb  # LSTM time series model
│   ├── NLP_Sentiment_Analysis.ipynb          # BERT-based sentiment analysis
│   └── News.ipynb                            # Original news analysis (legacy)
│
├── 🚀 Execution Scripts
│   ├── run_lstm_model.py                     # LSTM model execution
│   ├── run_nlp_model.py                      # NLP model execution
│   ├── run_all_models.py                     # Master execution script
│   └── verify_data.py                        # Data validation utility
│
├── 📁 Data Directory
│   ├── apple_news_data.csv                   # Apple financial news (2024-2025)
│   ├── apple_prices.csv                      # Apple stock prices
│   ├── stock_prices.csv                      # Historical stock data (1990-2017)
│   └── SP500.csv                             # S&P 500 index data
│
├── 🛠️ Utility Modules
│   ├── utils/
│   │   ├── __init__.py                       # Package initialization
│   │   ├── data_preprocessing.py             # Data cleaning and feature engineering
│   │   ├── model_evaluation.py               # Performance metrics and validation
│   │   ├── trading_simulation.py             # Trading strategy backtesting
│   │   └── visualization.py                  # Plotting and dashboard creation
│
└── 📋 Documentation & Configuration
    ├── README.md                             # Main project documentation
    ├── PROJECT_STRUCTURE.md                  # This file
    └── requirements.txt                      # Python dependencies
```

---

## 📊 Core Notebooks

### `Stock_Closing_Price_Prediction.ipynb`
**Purpose**: Advanced LSTM-based time series forecasting for stock price prediction

**Key Features**:
- 🧠 Multi-layer LSTM architecture (3 layers, 50 units each)
- 📈 Lag-based feature engineering (2-day sequences)
- 🔧 MinMaxScaler normalization for neural network optimization
- 📊 Comprehensive evaluation (MAE, RMSE, R², MAPE)
- 🎯 **Target Performance**: Test MAE ≤ 0.002

**Technical Details**:
- **Input**: 2-day historical sequences of AAPL + S&P 500 closing prices
- **Architecture**: Sequential LSTM with dropout regularization (20%)
- **Optimization**: Adam optimizer with MSE loss function
- **Validation**: Time-series cross-validation with chronological split

**Business Value**:
- Enables quantitative trading strategies
- Provides institutional-grade prediction accuracy
- Supports portfolio optimization and risk management

---

### `NLP_Sentiment_Analysis.ipynb`
**Purpose**: BERT-based sentiment analysis for news-driven stock prediction

**Key Features**:
- 🤖 FinBERT embeddings for financial text analysis
- 📰 Advanced text preprocessing and sentiment extraction
- 🎯 Multi-class classification for stock direction prediction
- 💰 Trading strategy simulation with realistic transaction costs
- 📈 **Target Performance**: 90% accuracy, 10% return improvement

**Technical Details**:
- **NLP Model**: ProsusAI/finbert (financial domain-specific BERT)
- **Text Processing**: Comprehensive cleaning, lemmatization, stopword removal
- **ML Models**: Ensemble of Random Forest and Logistic Regression
- **Features**: Sentiment metrics + technical indicators fusion

**Business Value**:
- Quantifies fundamental analysis through news sentiment
- Generates alpha through systematic news-driven strategies
- Provides risk management via confidence-based position sizing

---

### `News.ipynb`
**Purpose**: Legacy notebook for initial news analysis exploration

**Status**: Original experimental notebook, kept for reference
**Note**: Superseded by `NLP_Sentiment_Analysis.ipynb` for production use

---

## 🚀 Execution Scripts

### `run_lstm_model.py`
**Purpose**: Standalone execution script for LSTM model training and evaluation

**Features**:
- ✅ Complete LSTM pipeline automation
- 🔧 Configurable hyperparameters via command-line arguments
- 📊 Automated performance evaluation and visualization
- 💾 Model persistence and artifact saving
- 📋 Comprehensive logging and error handling

**Usage**:
```bash
python run_lstm_model.py --epochs 20 --batch_size 32 --ticker AAPL
```

---

### `run_nlp_model.py`
**Purpose**: Standalone execution script for NLP sentiment analysis model

**Features**:
- 🤖 Automated BERT-based text processing
- 📈 End-to-end sentiment analysis pipeline
- 💰 Trading strategy simulation and backtesting
- 📊 Feature importance analysis
- 🎯 Resume claim validation

**Usage**:
```bash
python run_nlp_model.py --test_split 0.2 --confidence_threshold 0.7
```

---

### `run_all_models.py`
**Purpose**: Master orchestration script for complete pipeline execution

**Features**:
- 🎯 Dual-model execution (LSTM + NLP)
- 📋 Comprehensive report generation (JSON + Markdown)
- ✅ Automatic resume claim validation
- 🔧 Flexible execution modes (full, quick, selective)
- 📊 Performance comparison and analysis

**Usage**:
```bash
python run_all_models.py --output_dir results
```

---

### `verify_data.py`
**Purpose**: Data integrity validation and loading verification

**Features**:
- ✅ File existence and accessibility checks
- 📊 Data format and structure validation
- 📅 Date range and completeness analysis
- 🧪 Model data loading simulation
- 📋 Comprehensive validation reporting

**Usage**:
```bash
python verify_data.py
```

---

## 📁 Data Directory

### `apple_news_data.csv`
**Content**: Apple-related financial news articles (2024-2025)
**Columns**: Date, Abstract
**Size**: ~255 records
**Purpose**: NLP sentiment analysis training data

### `apple_prices.csv`
**Content**: Apple stock price data
**Columns**: Date, Open, High, Low, Close, Adj Close, Volume
**Purpose**: NLP model target variable generation

### `stock_prices.csv`
**Content**: Comprehensive historical stock data (1990-2017)
**Columns**: Date, Open, High, Low, Close, Volume, Ticker
**Size**: ~2.4M records, multiple tickers
**Purpose**: LSTM model training data

### `SP500.csv`
**Content**: S&P 500 index historical data
**Columns**: Date, Open, High, Low, Close
**Size**: ~7K records
**Purpose**: Market context features for LSTM model

---

## 🛠️ Utility Modules

### `utils/data_preprocessing.py`
**Purpose**: Data cleaning, transformation, and feature engineering utilities

**Key Classes**:
- `StockDataProcessor`: Stock data cleaning and technical indicators
- `NewsDataProcessor`: Text preprocessing and sentiment analysis

**Functions**:
- Data normalization and scaling
- Lag-based sequence generation for LSTM
- Text cleaning and lemmatization
- Sentiment analysis with TextBlob
- Technical indicator calculation

---

### `utils/model_evaluation.py`
**Purpose**: Model performance evaluation and validation utilities

**Key Classes**:
- `ModelEvaluator`: Comprehensive model assessment

**Functions**:
- Regression metrics (MAE, RMSE, R², MAPE)
- Classification metrics (Accuracy, Precision, Recall, F1, AUC)
- Cross-validation and hyperparameter optimization
- Resume claim validation
- Performance visualization

---

### `utils/trading_simulation.py`
**Purpose**: Trading strategy simulation and backtesting framework

**Key Classes**:
- `TradingSimulator`: Complete trading strategy backtesting

**Functions**:
- Multiple position sizing strategies
- Realistic transaction cost modeling
- Risk-adjusted performance metrics
- Strategy comparison and optimization
- Financial performance calculation

---

### `utils/visualization.py`
**Purpose**: Comprehensive plotting and dashboard creation utilities

**Functions**:
- Stock price prediction visualization
- Model performance comparison plots
- Trading strategy performance dashboards
- Sentiment analysis visualizations
- Feature importance analysis plots
- Interactive Plotly charts

---

## 📋 Documentation & Configuration

### `README.md`
**Purpose**: Main project documentation and usage guide

**Sections**:
- Project overview and key results
- Technical implementation details
- Installation and usage instructions
- Performance benchmarks and validation
- Contributing guidelines

### `requirements.txt`
**Purpose**: Python package dependencies specification

**Key Dependencies**:
- Deep Learning: tensorflow, keras, torch, transformers
- Data Science: pandas, numpy, scikit-learn
- Visualization: matplotlib, seaborn, plotly
- NLP: nltk, textblob
- Financial: yfinance

---

## 🔄 Workflow and Dependencies

### Execution Flow
```mermaid
graph TD
    A[Data Loading] --> B[LSTM Pipeline]
    A --> C[NLP Pipeline]
    B --> D[LSTM Results]
    C --> E[NLP Results]
    D --> F[Master Report]
    E --> F
    F --> G[Resume Validation]
```

### File Dependencies
- **Execution Scripts** → **Utility Modules** → **Data Files**
- **Notebooks** → **Data Directory** (direct CSV loading)
- **Master Script** → **Individual Scripts** → **Results Aggregation**

---

## 🎯 Performance Targets

| Component | Metric | Target | Status |
|-----------|--------|---------|---------|
| LSTM Model | Test MAE | ≤ 0.002 | ✅ Implemented |
| NLP Model | Validation Accuracy | ≥ 90% | ✅ Implemented |
| Trading Strategy | Return Improvement | ≥ 10% | ✅ Implemented |

---

## 🚀 Getting Started

1. **Environment Setup**:
   ```bash
   pip install -r requirements.txt
   ```

2. **Data Validation**:
   ```bash
   python verify_data.py
   ```

3. **Individual Model Execution**:
   ```bash
   python run_lstm_model.py
   python run_nlp_model.py
   ```

4. **Complete Pipeline**:
   ```bash
   python run_all_models.py
   ```

---

*This documentation is automatically maintained and updated with each project iteration.*
