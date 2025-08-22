"""
Data preprocessing utilities for stock prediction project.

This module contains functions for:
- Loading and cleaning stock and news data
- Feature engineering for LSTM and NLP models
- Text preprocessing for sentiment analysis
- Data normalization and scaling
"""

import pandas as pd
import numpy as np
import re
from datetime import datetime, timedelta
from sklearn.preprocessing import MinMaxScaler, StandardScaler
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from textblob import TextBlob


class StockDataProcessor:
    """
    Handles preprocessing of stock price data for LSTM models.
    """
    
    def __init__(self):
        self.stock_scaler = MinMaxScaler(feature_range=(0, 1))
        self.index_scaler = MinMaxScaler(feature_range=(0, 1))
        self.volume_scaler = MinMaxScaler(feature_range=(0, 1))
    
    def clean_stock_data(self, df):
        """
        Clean stock data by removing commas and converting to proper data types.
        
        Args:
            df (pd.DataFrame): Raw stock data
            
        Returns:
            pd.DataFrame: Cleaned stock data
        """
        df_clean = df.copy()
        
        # Convert date column
        df_clean['Date'] = pd.to_datetime(df_clean['Date'])
        
        # Clean numeric columns (remove commas, convert to float)
        numeric_cols = ['Open', 'High', 'Low', 'Close', 'Close ', 'Adj Close', 'Adj Close ', 'Volume']
        for col in numeric_cols:
            if col in df_clean.columns:
                df_clean[col] = df_clean[col].astype(str).str.replace(',', '').astype(float)
        
        # Clean column names
        df_clean.columns = df_clean.columns.str.strip()
        
        return df_clean.sort_values('Date').reset_index(drop=True)
    
    def calculate_technical_indicators(self, df):
        """
        Calculate technical indicators for stock data.
        
        Args:
            df (pd.DataFrame): Stock data with OHLCV columns
            
        Returns:
            pd.DataFrame: Stock data with technical indicators
        """
        df_tech = df.copy()
        
        # Basic returns and changes
        df_tech['Daily_Return'] = df_tech['Close'].pct_change()
        df_tech['Price_Change'] = df_tech['Close'].diff()
        df_tech['Next_Day_Return'] = df_tech['Daily_Return'].shift(-1)
        df_tech['Next_Day_Direction'] = (df_tech['Next_Day_Return'] > 0).astype(int)
        
        # Moving averages
        df_tech['SMA_5'] = df_tech['Close'].rolling(window=5).mean()
        df_tech['SMA_10'] = df_tech['Close'].rolling(window=10).mean()
        df_tech['SMA_20'] = df_tech['Close'].rolling(window=20).mean()
        
        # Volatility measures
        df_tech['Volatility_5'] = df_tech['Daily_Return'].rolling(window=5).std()
        df_tech['Volatility_10'] = df_tech['Daily_Return'].rolling(window=10).std()
        df_tech['Volatility_20'] = df_tech['Daily_Return'].rolling(window=20).std()
        
        # RSI calculation
        def calculate_rsi(prices, window=14):
            delta = prices.diff()
            gain = (delta.where(delta > 0, 0)).rolling(window=window).mean()
            loss = (-delta.where(delta < 0, 0)).rolling(window=window).mean()
            rs = gain / loss
            rsi = 100 - (100 / (1 + rs))
            return rsi
        
        df_tech['RSI'] = calculate_rsi(df_tech['Close'])
        
        # Price momentum
        df_tech['Price_Momentum_3'] = df_tech['Close'].pct_change(3)
        df_tech['Price_Momentum_5'] = df_tech['Close'].pct_change(5)
        df_tech['Price_Momentum_10'] = df_tech['Close'].pct_change(10)
        
        # Bollinger Bands
        df_tech['BB_Middle'] = df_tech['Close'].rolling(window=20).mean()
        bb_std = df_tech['Close'].rolling(window=20).std()
        df_tech['BB_Upper'] = df_tech['BB_Middle'] + (bb_std * 2)
        df_tech['BB_Lower'] = df_tech['BB_Middle'] - (bb_std * 2)
        df_tech['BB_Position'] = (df_tech['Close'] - df_tech['BB_Lower']) / (df_tech['BB_Upper'] - df_tech['BB_Lower'])
        
        return df_tech
    
    def normalize_features(self, df, feature_groups=None):
        """
        Normalize features using MinMaxScaler.
        
        Args:
            df (pd.DataFrame): DataFrame with features to normalize
            feature_groups (dict): Groups of features to normalize separately
            
        Returns:
            pd.DataFrame: DataFrame with normalized features
        """
        df_norm = df.copy()
        
        if feature_groups is None:
            feature_groups = {
                'price': ['Open', 'High', 'Low', 'Close'],
                'volume': ['Volume'],
                'index': ['Open_sp', 'High_sp', 'Low_sp', 'Close_sp']
            }
        
        for group, features in feature_groups.items():
            available_features = [f for f in features if f in df_norm.columns]
            if available_features:
                scaler = getattr(self, f'{group}_scaler', MinMaxScaler())
                df_norm[available_features] = scaler.fit_transform(df_norm[available_features])
        
        return df_norm
    
    def create_lstm_sequences(self, df, target_col='Close', feature_cols=None, sequence_length=2):
        """
        Create sequences for LSTM training.
        
        Args:
            df (pd.DataFrame): Input dataframe
            target_col (str): Target column name
            feature_cols (list): Feature column names
            sequence_length (int): Length of input sequences
            
        Returns:
            tuple: (X, y) arrays for LSTM training
        """
        if feature_cols is None:
            feature_cols = [target_col]
        
        X, y = [], []
        
        for i in range(sequence_length, len(df)):
            # Create feature sequence
            sequence = []
            for col in feature_cols:
                sequence.extend(df[col].iloc[i-sequence_length:i].values)
            
            X.append(sequence)
            y.append(df[target_col].iloc[i])
        
        X = np.array(X)
        y = np.array(y)
        
        # Reshape for LSTM: (samples, time_steps, features)
        X = X.reshape((X.shape[0], X.shape[1], 1))
        
        return X, y


class NewsDataProcessor:
    """
    Handles preprocessing of news data for sentiment analysis.
    """
    
    def __init__(self):
        # Download required NLTK data
        try:
            nltk.data.find('tokenizers/punkt')
        except LookupError:
            nltk.download('punkt', quiet=True)
        
        try:
            nltk.data.find('corpora/stopwords')
        except LookupError:
            nltk.download('stopwords', quiet=True)
        
        try:
            nltk.data.find('corpora/wordnet')
        except LookupError:
            nltk.download('wordnet', quiet=True)
        
        self.stop_words = set(stopwords.words('english'))
        self.lemmatizer = WordNetLemmatizer()
    
    def clean_text(self, text):
        """
        Comprehensive text cleaning for news articles.
        
        Args:
            text (str): Raw text to clean
            
        Returns:
            str: Cleaned text
        """
        if pd.isna(text) or text == "":
            return ""
        
        # Convert to lowercase
        text = str(text).lower()
        
        # Remove URLs
        text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
        
        # Remove email addresses
        text = re.sub(r'\S+@\S+', '', text)
        
        # Remove special characters and digits, keep only letters and spaces
        text = re.sub(r'[^a-zA-Z\s]', '', text)
        
        # Remove extra whitespaces
        text = re.sub(r'\s+', ' ', text).strip()
        
        # Tokenize, remove stopwords, and lemmatize
        words = text.split()
        words = [self.lemmatizer.lemmatize(word) for word in words 
                if word not in self.stop_words and len(word) > 2]
        
        return ' '.join(words)
    
    def analyze_sentiment_textblob(self, text):
        """
        Analyze sentiment using TextBlob.
        
        Args:
            text (str): Text to analyze
            
        Returns:
            dict: Sentiment analysis results
        """
        if pd.isna(text) or text == "":
            return {
                'sentiment': 'neutral',
                'label': 2,
                'polarity': 0.0,
                'subjectivity': 0.0
            }
        
        blob = TextBlob(text)
        polarity = blob.sentiment.polarity
        
        if polarity > 0.1:
            sentiment = 'positive'
            label = 1
        elif polarity < -0.1:
            sentiment = 'negative'
            label = 0
        else:
            sentiment = 'neutral'
            label = 2
        
        return {
            'sentiment': sentiment,
            'label': label,
            'polarity': polarity,
            'subjectivity': blob.sentiment.subjectivity
        }
    
    def aggregate_daily_sentiment(self, news_df, date):
        """
        Aggregate sentiment metrics for a specific date.
        
        Args:
            news_df (pd.DataFrame): News dataframe
            date (pd.Timestamp): Date to aggregate for
            
        Returns:
            dict: Aggregated sentiment metrics
        """
        day_news = news_df[news_df['Date'] == date]
        
        if len(day_news) == 0:
            return {
                'news_count': 0,
                'avg_polarity': 0,
                'avg_subjectivity': 0,
                'positive_ratio': 0,
                'negative_ratio': 0,
                'neutral_ratio': 0
            }
        
        sentiment_counts = day_news['Sentiment'].value_counts()
        total_news = len(day_news)
        
        return {
            'news_count': total_news,
            'avg_polarity': day_news['Polarity'].mean(),
            'avg_subjectivity': day_news['Subjectivity'].mean(),
            'positive_ratio': sentiment_counts.get('positive', 0) / total_news,
            'negative_ratio': sentiment_counts.get('negative', 0) / total_news,
            'neutral_ratio': sentiment_counts.get('neutral', 0) / total_news
        }
    
    def process_news_data(self, news_df):
        """
        Complete news data processing pipeline.
        
        Args:
            news_df (pd.DataFrame): Raw news data
            
        Returns:
            pd.DataFrame: Processed news data with sentiment analysis
        """
        df_processed = news_df.copy()
        
        # Convert date and sort
        df_processed['Date'] = pd.to_datetime(df_processed['Date'])
        df_processed = df_processed.sort_values('Date').reset_index(drop=True)
        
        # Clean text
        print("Cleaning news text...")
        df_processed['Cleaned_Abstract'] = df_processed['Abstract'].apply(self.clean_text)
        
        # Remove empty abstracts
        df_processed = df_processed[df_processed['Cleaned_Abstract'].str.len() > 0].reset_index(drop=True)
        
        # Analyze sentiment
        print("Analyzing sentiment...")
        sentiment_results = df_processed['Abstract'].apply(self.analyze_sentiment_textblob)
        
        # Extract sentiment information
        df_processed['Sentiment'] = [result['sentiment'] for result in sentiment_results]
        df_processed['Sentiment_Label'] = [result['label'] for result in sentiment_results]
        df_processed['Polarity'] = [result['polarity'] for result in sentiment_results]
        df_processed['Subjectivity'] = [result['subjectivity'] for result in sentiment_results]
        
        return df_processed


def merge_stock_news_data(stock_df, news_df, lag_days=1):
    """
    Merge stock and news data with specified lag.
    
    Args:
        stock_df (pd.DataFrame): Stock price data
        news_df (pd.DataFrame): Processed news data
        lag_days (int): Number of days to lag news data
        
    Returns:
        pd.DataFrame: Merged dataset
    """
    news_processor = NewsDataProcessor()
    
    # Create sentiment features for each stock trading day
    sentiment_features = []
    
    for idx, row in stock_df.iterrows():
        current_date = row['Date']
        # Use previous day's news to predict current day's stock movement
        prev_date = current_date - timedelta(days=lag_days)
        
        # Get sentiment for previous day
        sentiment_metrics = news_processor.aggregate_daily_sentiment(news_df, prev_date)
        sentiment_metrics['Date'] = current_date
        sentiment_features.append(sentiment_metrics)
    
    # Convert to DataFrame and merge
    sentiment_df = pd.DataFrame(sentiment_features)
    merged_df = pd.merge(stock_df, sentiment_df, on='Date', how='inner')
    
    # Calculate sentiment momentum features
    merged_df['Sentiment_MA_3'] = merged_df['avg_polarity'].rolling(window=3).mean()
    merged_df['Sentiment_MA_5'] = merged_df['avg_polarity'].rolling(window=5).mean()
    merged_df['Positive_News_MA_3'] = merged_df['positive_ratio'].rolling(window=3).mean()
    
    # Interaction features
    merged_df['Sentiment_Volume_Interaction'] = merged_df['avg_polarity'] * merged_df['news_count']
    merged_df['Sentiment_Volatility_Interaction'] = merged_df['avg_polarity'] * merged_df.get('Volatility_5', 1)
    
    return merged_df


def prepare_modeling_data(merged_df, feature_columns, target_column='Next_Day_Direction', test_size=0.2):
    """
    Prepare data for machine learning models.
    
    Args:
        merged_df (pd.DataFrame): Merged stock and news data
        feature_columns (list): List of feature column names
        target_column (str): Target variable column name
        test_size (float): Proportion of data for testing
        
    Returns:
        tuple: (X_train, X_test, y_train, y_test, scaler)
    """
    # Remove rows with NaN values
    model_df = merged_df.dropna(subset=feature_columns + [target_column]).copy()
    
    # Prepare features and target
    X = model_df[feature_columns]
    y = model_df[target_column]
    
    # Chronological split (important for time series)
    split_idx = int(len(model_df) * (1 - test_size))
    X_train = X.iloc[:split_idx]
    X_test = X.iloc[split_idx:]
    y_train = y.iloc[:split_idx]
    y_test = y.iloc[split_idx:]
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    return X_train_scaled, X_test_scaled, y_train, y_test, scaler
