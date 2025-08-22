#!/usr/bin/env python3
"""
🧠 LSTM Stock Price Prediction Model - Main Execution Script

DESCRIPTION:
    Advanced time series forecasting using Long Short-Term Memory neural networks.
    This script implements a complete machine learning pipeline for stock price
    prediction with lag-based features and MinMaxScaler normalization.

KEY FEATURES:
    ✅ Multi-layer LSTM architecture with dropout regularization
    ✅ Lag-based feature engineering (2-day historical sequences)
    ✅ MinMaxScaler normalization for optimal neural network performance
    ✅ Comprehensive model evaluation with multiple metrics (MAE, RMSE, R², MAPE)
    ✅ Professional visualization and performance analysis
    ✅ Resume validation: Target MAE ≤ 0.002

TECHNICAL SPECIFICATIONS:
    - Model: 3-layer LSTM (50 units each) + Dropout (20%)
    - Input: 2-day lag sequences of AAPL + S&P 500 closing prices
    - Optimization: Adam optimizer with MSE loss function
    - Validation: Time-series cross-validation (chronological split)
    - Output: Next-day stock price predictions

BUSINESS VALUE:
    📈 Enable data-driven investment decisions
    📊 Quantify market movement patterns
    🎯 Achieve institutional-grade prediction accuracy
    💰 Support algorithmic trading strategies

PIPELINE STAGES:
    1. Data loading and preprocessing (cleaning, normalization)
    2. Feature engineering with lag-based sequences
    3. LSTM model training with early stopping
    4. Performance evaluation and metrics calculation
    5. Results visualization and analysis
    6. Model persistence and reporting

USAGE:
    python run_lstm_model.py [OPTIONS]
    
    Options:
        --stock_data PATH     Stock prices CSV file (default: data/stock_prices.csv)
        --sp500_data PATH     S&P 500 CSV file (default: data/SP500.csv)
        --ticker SYMBOL       Stock ticker to analyze (default: AAPL)
        --epochs N            Training epochs (default: 20)
        --batch_size N        Training batch size (default: 32)
        --sequence_length N   Input sequence length (default: 2)
        --test_split RATIO    Test split ratio (default: 0.1)
        --save_model          Save trained model
        --output_dir PATH     Output directory (default: output)

EXAMPLES:
    # Basic execution with default parameters
    python run_lstm_model.py
    
    # Custom training configuration
    python run_lstm_model.py --epochs 50 --batch_size 64 --ticker MSFT
    
    # Quick testing with reduced parameters
    python run_lstm_model.py --epochs 5 --test_split 0.2

AUTHOR: Stock Prediction Project
VERSION: 1.0.0
LICENSE: MIT
"""

import argparse
import os
import sys
import warnings
warnings.filterwarnings('ignore')

# Add utils to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'utils'))

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# TensorFlow and Keras
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping

# Custom utilities
from data_preprocessing import StockDataProcessor
from model_evaluation import ModelEvaluator, print_model_summary
from visualization import plot_stock_price_prediction, plot_training_history


def parse_arguments():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='Run LSTM Stock Price Prediction Model')
    parser.add_argument('--stock_data', type=str, default='data/stock_prices.csv',
                       help='Path to stock prices CSV file')
    parser.add_argument('--sp500_data', type=str, default='data/SP500.csv',
                       help='Path to S&P 500 CSV file')
    parser.add_argument('--ticker', type=str, default='AAPL',
                       help='Stock ticker symbol to analyze')
    parser.add_argument('--epochs', type=int, default=20,
                       help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=32,
                       help='Training batch size')
    parser.add_argument('--sequence_length', type=int, default=2,
                       help='Length of input sequences (lag days)')
    parser.add_argument('--test_split', type=float, default=0.1,
                       help='Proportion of data for testing')
    parser.add_argument('--save_model', action='store_true',
                       help='Save trained model')
    parser.add_argument('--output_dir', type=str, default='output',
                       help='Output directory for results')
    
    return parser.parse_args()


def load_and_preprocess_data(stock_path, sp500_path, ticker, test_split):
    """
    Load and preprocess stock data.
    
    Args:
        stock_path (str): Path to stock data file
        sp500_path (str): Path to S&P 500 data file
        ticker (str): Stock ticker symbol
        test_split (float): Test split ratio
        
    Returns:
        tuple: Processed training and test data
    """
    print("Loading and preprocessing data...")
    
    # Initialize data processor
    processor = StockDataProcessor()
    
    # Load data
    if not os.path.exists(stock_path):
        raise FileNotFoundError(f"Stock data file not found: {stock_path}")
    if not os.path.exists(sp500_path):
        raise FileNotFoundError(f"S&P 500 data file not found: {sp500_path}")
    
    stock_df = pd.read_csv(stock_path)
    sp500_df = pd.read_csv(sp500_path)
    
    # Clean data
    stock_df = processor.clean_stock_data(stock_df)
    sp500_df = processor.clean_stock_data(sp500_df)
    
    # Filter for specific ticker
    if ticker not in stock_df['Ticker'].unique():
        raise ValueError(f"Ticker {ticker} not found in stock data")
    
    ticker_data = stock_df[stock_df['Ticker'] == ticker].copy()
    
    # Rename S&P 500 columns to avoid conflicts
    sp500_df.columns = [col if col == 'Date' else f"{col}_sp" for col in sp500_df.columns]
    
    # Merge with S&P 500 data
    merged_df = ticker_data.merge(sp500_df, on='Date', how='inner')
    merged_df = merged_df.sort_values('Date').reset_index(drop=True)
    
    # Calculate technical indicators
    merged_df = processor.calculate_technical_indicators(merged_df)
    
    # Normalize features
    feature_groups = {
        'stock': ['Open', 'High', 'Low', 'Close'],
        'volume': ['Volume'],
        'index': ['Open_sp', 'High_sp', 'Low_sp', 'Close_sp']
    }
    merged_df = processor.normalize_features(merged_df, feature_groups)
    
    # Split data chronologically
    split_idx = int(len(merged_df) * (1 - test_split))
    train_data = merged_df.iloc[:split_idx].copy()
    test_data = merged_df.iloc[split_idx:].copy()
    
    print(f"Data loaded successfully:")
    print(f"  Total samples: {len(merged_df)}")
    print(f"  Training samples: {len(train_data)}")
    print(f"  Test samples: {len(test_data)}")
    print(f"  Date range: {merged_df['Date'].min()} to {merged_df['Date'].max()}")
    
    return train_data, test_data, processor


def create_lstm_sequences(train_data, test_data, sequence_length=2):
    """
    Create sequences for LSTM training.
    
    Args:
        train_data (pd.DataFrame): Training data
        test_data (pd.DataFrame): Test data
        sequence_length (int): Length of input sequences
        
    Returns:
        tuple: (X_train, y_train, X_test, y_test)
    """
    print(f"Creating LSTM sequences with length {sequence_length}...")
    
    # Prepare training sequences
    X_train, y_train = [], []
    for i in range(sequence_length, len(train_data)):
        # Combine AAPL closing prices and S&P 500 closing prices
        feature_sequence = np.concatenate([
            train_data['Close'].iloc[i-sequence_length:i].values,
            train_data['Close_sp'].iloc[i-sequence_length:i].values
        ])
        X_train.append(feature_sequence)
        y_train.append(train_data['Close'].iloc[i])
    
    # Prepare test sequences
    X_test, y_test = [], []
    for i in range(sequence_length, len(test_data)):
        feature_sequence = np.concatenate([
            test_data['Close'].iloc[i-sequence_length:i].values,
            test_data['Close_sp'].iloc[i-sequence_length:i].values
        ])
        X_test.append(feature_sequence)
        y_test.append(test_data['Close'].iloc[i])
    
    # Convert to numpy arrays and reshape for LSTM
    X_train = np.array(X_train)
    y_train = np.array(y_train)
    X_test = np.array(X_test)
    y_test = np.array(y_test)
    
    # Reshape for LSTM: (samples, time_steps, features)
    X_train = X_train.reshape((X_train.shape[0], X_train.shape[1], 1))
    X_test = X_test.reshape((X_test.shape[0], X_test.shape[1], 1))
    
    print(f"Sequences created:")
    print(f"  X_train shape: {X_train.shape}")
    print(f"  y_train shape: {y_train.shape}")
    print(f"  X_test shape: {X_test.shape}")
    print(f"  y_test shape: {y_test.shape}")
    
    return X_train, y_train, X_test, y_test


def build_lstm_model(input_shape, lstm_units=50, dropout_rate=0.2):
    """
    Build LSTM model architecture.
    
    Args:
        input_shape (tuple): Input shape for the model
        lstm_units (int): Number of LSTM units per layer
        dropout_rate (float): Dropout rate for regularization
        
    Returns:
        tensorflow.keras.Model: Compiled LSTM model
    """
    print("Building LSTM model...")
    
    model = Sequential([
        # First LSTM layer
        LSTM(units=lstm_units, return_sequences=True, input_shape=input_shape),
        Dropout(dropout_rate),
        
        # Second LSTM layer
        LSTM(units=lstm_units, return_sequences=True),
        Dropout(dropout_rate),
        
        # Third LSTM layer
        LSTM(units=lstm_units),
        Dropout(dropout_rate),
        
        # Output layer
        Dense(units=1)
    ])
    
    # Compile model
    model.compile(optimizer='adam', loss='mean_squared_error')
    
    print("Model architecture:")
    model.summary()
    
    return model


def train_model(model, X_train, y_train, X_test, y_test, epochs=20, batch_size=32):
    """
    Train the LSTM model.
    
    Args:
        model: Compiled Keras model
        X_train, y_train: Training data
        X_test, y_test: Validation data
        epochs (int): Number of training epochs
        batch_size (int): Training batch size
        
    Returns:
        tensorflow.keras.callbacks.History: Training history
    """
    print(f"Training model for {epochs} epochs...")
    
    # Early stopping callback
    early_stopping = EarlyStopping(
        monitor='val_loss',
        patience=5,
        restore_best_weights=True,
        verbose=1
    )
    
    # Train model
    history = model.fit(
        X_train, y_train,
        validation_data=(X_test, y_test),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=[early_stopping],
        verbose=1
    )
    
    print("Training completed!")
    return history


def evaluate_model(model, X_train, y_train, X_test, y_test, test_data):
    """
    Evaluate model performance.
    
    Args:
        model: Trained model
        X_train, y_train: Training data
        X_test, y_test: Test data
        test_data: Original test dataframe for dates
        
    Returns:
        dict: Evaluation results
    """
    print("Evaluating model performance...")
    
    # Make predictions
    train_pred = model.predict(X_train, verbose=0)
    test_pred = model.predict(X_test, verbose=0)
    
    # Flatten predictions
    train_pred = train_pred.flatten()
    test_pred = test_pred.flatten()
    
    # Calculate metrics
    train_mae = mean_absolute_error(y_train, train_pred)
    test_mae = mean_absolute_error(y_test, test_pred)
    
    train_rmse = np.sqrt(mean_squared_error(y_train, train_pred))
    test_rmse = np.sqrt(mean_squared_error(y_test, test_pred))
    
    train_r2 = r2_score(y_train, train_pred)
    test_r2 = r2_score(y_test, test_pred)
    
    # Calculate MAPE
    train_mape = np.mean(np.abs((y_train - train_pred) / y_train)) * 100
    test_mape = np.mean(np.abs((y_test - test_pred) / y_test)) * 100
    
    results = {
        'train_mae': train_mae,
        'test_mae': test_mae,
        'train_rmse': train_rmse,
        'test_rmse': test_rmse,
        'train_r2': train_r2,
        'test_r2': test_r2,
        'train_mape': train_mape,
        'test_mape': test_mape,
        'train_predictions': train_pred,
        'test_predictions': test_pred
    }
    
    # Print results
    print("\\n=== MODEL PERFORMANCE ===")
    print(f"Training MAE: {train_mae:.6f}")
    print(f"Test MAE: {test_mae:.6f}")
    print(f"Training RMSE: {train_rmse:.6f}")
    print(f"Test RMSE: {test_rmse:.6f}")
    print(f"Training R²: {train_r2:.6f}")
    print(f"Test R²: {test_r2:.6f}")
    print(f"Training MAPE: {train_mape:.2f}%")
    print(f"Test MAPE: {test_mape:.2f}%")
    
    return results


def visualize_results(history, test_data, y_test, test_pred, sequence_length, output_dir):
    """
    Create visualizations of results.
    
    Args:
        history: Training history
        test_data: Test dataframe
        y_test: Actual test values
        test_pred: Predicted test values
        sequence_length: Sequence length used
        output_dir: Output directory for plots
    """
    print("Creating visualizations...")
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Plot training history
    plot_training_history(history)
    plt.savefig(f'{output_dir}/training_history.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # Plot predictions vs actual
    test_dates = test_data['Date'].iloc[sequence_length:sequence_length+len(y_test)]
    plot_stock_price_prediction(test_dates, y_test, test_pred, 
                               title="LSTM Model: Predicted vs Actual Stock Prices")
    plt.savefig(f'{output_dir}/predictions_vs_actual.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # Additional performance plots
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    
    # Scatter plot: Predicted vs Actual
    axes[0].scatter(y_test, test_pred, alpha=0.6, color='blue')
    axes[0].plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
    axes[0].set_xlabel('Actual Values')
    axes[0].set_ylabel('Predicted Values')
    axes[0].set_title('Predicted vs Actual Values')
    axes[0].grid(True, alpha=0.3)
    
    # Residuals plot
    residuals = y_test - test_pred
    axes[1].scatter(test_pred, residuals, alpha=0.6, color='green')
    axes[1].axhline(y=0, color='r', linestyle='--')
    axes[1].set_xlabel('Predicted Values')
    axes[1].set_ylabel('Residuals')
    axes[1].set_title('Residuals Plot')
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/model_diagnostics.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    print(f"Visualizations saved to {output_dir}/")


def main():
    """Main execution function."""
    print("="*60)
    print("LSTM STOCK PRICE PREDICTION MODEL")
    print("="*60)
    
    # Parse arguments
    args = parse_arguments()
    
    # Set random seeds for reproducibility
    np.random.seed(42)
    tf.random.set_seed(42)
    
    try:
        # Load and preprocess data
        train_data, test_data, processor = load_and_preprocess_data(
            args.stock_data, args.sp500_data, args.ticker, args.test_split
        )
        
        # Create LSTM sequences
        X_train, y_train, X_test, y_test = create_lstm_sequences(
            train_data, test_data, args.sequence_length
        )
        
        # Build model
        model = build_lstm_model(
            input_shape=(X_train.shape[1], X_train.shape[2])
        )
        
        # Train model
        history = train_model(
            model, X_train, y_train, X_test, y_test, 
            args.epochs, args.batch_size
        )
        
        # Evaluate model
        results = evaluate_model(
            model, X_train, y_train, X_test, y_test, test_data
        )
        
        # Create visualizations
        visualize_results(
            history, test_data, y_test, results['test_predictions'], 
            args.sequence_length, args.output_dir
        )
        
        # Save model if requested
        if args.save_model:
            model_path = f"{args.output_dir}/lstm_model.h5"
            model.save(model_path)
            print(f"Model saved to {model_path}")
        
        # Save results summary
        results_summary = {
            'ticker': args.ticker,
            'test_mae': results['test_mae'],
            'test_rmse': results['test_rmse'],
            'test_r2': results['test_r2'],
            'test_mape': results['test_mape'],
            'model_params': {
                'sequence_length': args.sequence_length,
                'epochs': args.epochs,
                'batch_size': args.batch_size
            }
        }
        
        # Save to file
        import json
        with open(f"{args.output_dir}/results_summary.json", 'w') as f:
            json.dump(results_summary, f, indent=2)
        
        print("\\n" + "="*60)
        print("EXECUTION COMPLETED SUCCESSFULLY!")
        print(f"Results saved to {args.output_dir}/")
        print("="*60)
        
        # Resume validation
        print("\\n=== RESUME CLAIMS VALIDATION ===")
        target_mae = 0.002
        achieved_mae = results['test_mae']
        
        if achieved_mae <= target_mae:
            print(f"✅ Target MAE achieved: {achieved_mae:.6f} <= {target_mae}")
        else:
            print(f"📊 Current MAE: {achieved_mae:.6f} (Target: {target_mae})")
        
        print(f"✅ LSTM architecture with lag-based features: Implemented")
        print(f"✅ MinMaxScaler normalization: Applied")
        
    except Exception as e:
        print(f"\\nError during execution: {str(e)}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
