#!/usr/bin/env python3
"""
Data verification script to ensure all data files are properly organized and accessible.

This script checks:
1. Data file existence and accessibility
2. Basic data integrity
3. File format consistency
4. Data date ranges and completeness

Usage:
    python verify_data.py
"""

import pandas as pd
import os
from datetime import datetime


def verify_file_exists(file_path):
    """Check if file exists and return file size."""
    if os.path.exists(file_path):
        size = os.path.getsize(file_path)
        return True, size
    return False, 0


def verify_data_files():
    """Verify all data files in the data directory."""
    print("="*60)
    print("DATA FILE VERIFICATION")
    print("="*60)
    
    data_files = {
        'apple_news_data.csv': 'Apple News Dataset (2024-2025)',
        'apple_prices.csv': 'Apple Stock Prices',
        'stock_prices.csv': 'Historical Stock Data (1990-2017)',
        'SP500.csv': 'S&P 500 Historical Data'
    }
    
    all_files_ok = True
    
    for filename, description in data_files.items():
        file_path = f"data/{filename}"
        exists, size = verify_file_exists(file_path)
        
        print(f"\n📁 {description}")
        print(f"   File: {file_path}")
        
        if exists:
            print(f"   ✅ EXISTS (Size: {size:,} bytes)")
            
            try:
                # Try to load the file
                df = pd.read_csv(file_path)
                print(f"   ✅ READABLE (Shape: {df.shape})")
                
                # Check for basic columns
                if 'Date' in df.columns:
                    df['Date'] = pd.to_datetime(df['Date'], errors='coerce')
                    date_range = f"{df['Date'].min()} to {df['Date'].max()}"
                    print(f"   ✅ DATE RANGE: {date_range}")
                
                # Show sample columns
                print(f"   📊 COLUMNS: {list(df.columns)}")
                
                # Check for missing data
                missing_data = df.isnull().sum().sum()
                if missing_data > 0:
                    print(f"   ⚠️ MISSING VALUES: {missing_data}")
                else:
                    print(f"   ✅ NO MISSING VALUES")
                
            except Exception as e:
                print(f"   ❌ ERROR READING FILE: {str(e)}")
                all_files_ok = False
                
        else:
            print(f"   ❌ FILE NOT FOUND")
            all_files_ok = False
    
    # Summary
    print("\n" + "="*60)
    if all_files_ok:
        print("🎉 ALL DATA FILES VERIFIED SUCCESSFULLY!")
        print("✅ Ready to run LSTM and NLP models")
    else:
        print("❌ SOME DATA FILES HAVE ISSUES")
        print("Please check the errors above before running models")
    print("="*60)
    
    return all_files_ok


def test_data_loading():
    """Test data loading with the exact same code used in the models."""
    print("\n" + "="*60)
    print("TESTING MODEL DATA LOADING")
    print("="*60)
    
    try:
        print("\n🧠 Testing LSTM Model Data Loading...")
        # LSTM model data loading
        stock_df = pd.read_csv('data/stock_prices.csv')
        sp500_df = pd.read_csv('data/SP500.csv')
        
        print(f"   ✅ Stock data loaded: {stock_df.shape}")
        print(f"   ✅ S&P 500 data loaded: {sp500_df.shape}")
        
        # Check for AAPL data
        if 'Ticker' in stock_df.columns:
            aapl_data = stock_df[stock_df['Ticker'] == 'AAPL']
            print(f"   ✅ AAPL data found: {len(aapl_data)} records")
        
        print("\n📰 Testing NLP Model Data Loading...")
        # NLP model data loading
        news_df = pd.read_csv('data/apple_news_data.csv')
        apple_prices_df = pd.read_csv('data/apple_prices.csv')
        
        print(f"   ✅ News data loaded: {news_df.shape}")
        print(f"   ✅ Apple prices loaded: {apple_prices_df.shape}")
        
        # Check date overlap
        news_df['Date'] = pd.to_datetime(news_df['Date'])
        apple_prices_df['Date'] = pd.to_datetime(apple_prices_df['Date'])
        
        news_date_range = (news_df['Date'].min(), news_df['Date'].max())
        stock_date_range = (apple_prices_df['Date'].min(), apple_prices_df['Date'].max())
        
        print(f"   📅 News date range: {news_date_range[0]} to {news_date_range[1]}")
        print(f"   📅 Stock date range: {stock_date_range[0]} to {stock_date_range[1]}")
        
        # Check for overlap
        overlap = (max(news_date_range[0], stock_date_range[0]), 
                  min(news_date_range[1], stock_date_range[1]))
        
        if overlap[0] <= overlap[1]:
            print(f"   ✅ Date overlap found: {overlap[0]} to {overlap[1]}")
        else:
            print(f"   ⚠️ No date overlap between news and stock data")
        
        print("\n✅ ALL DATA LOADING TESTS PASSED!")
        
    except Exception as e:
        print(f"\n❌ DATA LOADING TEST FAILED: {str(e)}")
        return False
    
    return True


def main():
    """Main verification function."""
    print(f"Starting data verification at {datetime.now()}")
    
    # Verify data files
    files_ok = verify_data_files()
    
    # Test data loading
    loading_ok = test_data_loading()
    
    # Final status
    print("\n" + "="*60)
    print("FINAL VERIFICATION STATUS")
    print("="*60)
    
    if files_ok and loading_ok:
        print("🎉 ALL VERIFICATIONS PASSED!")
        print("✅ Project is ready for execution")
        print("\nNext steps:")
        print("1. Run LSTM model: python run_lstm_model.py")
        print("2. Run NLP model: python run_nlp_model.py")
        print("3. Run both models: python run_all_models.py")
    else:
        print("❌ VERIFICATION FAILED!")
        print("Please fix the issues above before running the models")
    
    print("="*60)
    return files_ok and loading_ok


if __name__ == "__main__":
    success = main()
    exit(0 if success else 1)
