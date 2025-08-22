"""
Visualization utilities for stock prediction project.

This module contains functions for:
- Stock price and prediction visualization
- Model performance plots
- Trading strategy comparisons
- Sentiment analysis visualizations
"""

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
from datetime import datetime
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import plotly.express as px


# Set style for matplotlib
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")


def plot_stock_price_prediction(dates, actual_prices, predicted_prices, 
                               title="Stock Price Prediction", figsize=(12, 6)):
    """
    Plot actual vs predicted stock prices.
    
    Args:
        dates (array-like): Date array
        actual_prices (array-like): Actual stock prices
        predicted_prices (array-like): Predicted stock prices
        title (str): Plot title
        figsize (tuple): Figure size
    """
    plt.figure(figsize=figsize)
    
    plt.plot(dates, actual_prices, label='Actual Prices', linewidth=2, alpha=0.8)
    plt.plot(dates, predicted_prices, label='Predicted Prices', linewidth=2, alpha=0.8)
    
    plt.title(title, fontsize=16, fontweight='bold')
    plt.xlabel('Date', fontsize=12)
    plt.ylabel('Stock Price', fontsize=12)
    plt.legend(fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.xticks(rotation=45)
    
    plt.tight_layout()
    plt.show()


def plot_training_history(history, figsize=(15, 5)):
    """
    Plot training history for neural network models.
    
    Args:
        history: Keras training history object
        figsize (tuple): Figure size
    """
    fig, axes = plt.subplots(1, 2, figsize=figsize)
    
    # Training and validation loss
    axes[0].plot(history.history['loss'], label='Training Loss', linewidth=2)
    axes[0].plot(history.history['val_loss'], label='Validation Loss', linewidth=2)
    axes[0].set_title('Model Loss During Training', fontsize=14, fontweight='bold')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Learning rate (if available)
    if 'lr' in history.history:
        axes[1].plot(history.history['lr'], label='Learning Rate', linewidth=2)
        axes[1].set_title('Learning Rate Schedule', fontsize=14, fontweight='bold')
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('Learning Rate')
        axes[1].set_yscale('log')
        axes[1].grid(True, alpha=0.3)
    else:
        # Alternative: plot prediction vs actual scatter
        axes[1].text(0.5, 0.5, 'Additional metrics\nnot available', 
                    ha='center', va='center', fontsize=12)
        axes[1].set_title('Additional Training Metrics', fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    plt.show()


def plot_model_performance_comparison(model_results, metric='accuracy', figsize=(10, 6)):
    """
    Plot comparison of multiple models.
    
    Args:
        model_results (dict): Dictionary of model results
        metric (str): Metric to compare
        figsize (tuple): Figure size
    """
    model_names = list(model_results.keys())
    metric_values = [model_results[name][metric] for name in model_names]
    
    plt.figure(figsize=figsize)
    
    bars = plt.bar(model_names, metric_values, alpha=0.8)
    
    # Add value labels on bars
    for bar, value in zip(bars, metric_values):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f'{value:.4f}\n({value*100:.1f}%)', ha='center', va='bottom', fontweight='bold')
    
    plt.title(f'Model {metric.title()} Comparison', fontsize=16, fontweight='bold')
    plt.ylabel(metric.title(), fontsize=12)
    plt.ylim(0, max(metric_values) * 1.2)
    plt.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.show()


def plot_confusion_matrix_enhanced(y_true, y_pred, class_names=None, figsize=(8, 6)):
    """
    Plot enhanced confusion matrix with percentages.
    
    Args:
        y_true (array-like): True labels
        y_pred (array-like): Predicted labels
        class_names (list): Class names for labels
        figsize (tuple): Figure size
    """
    from sklearn.metrics import confusion_matrix
    
    cm = confusion_matrix(y_true, y_pred)
    cm_percent = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis] * 100
    
    plt.figure(figsize=figsize)
    
    # Create annotations with both count and percentage
    annotations = []
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            annotations.append(f'{cm[i,j]}\n({cm_percent[i,j]:.1f}%)')
    
    annotations = np.array(annotations).reshape(cm.shape)
    
    sns.heatmap(cm, annot=annotations, fmt='', cmap='Blues', 
                xticklabels=class_names, yticklabels=class_names)
    
    plt.title('Confusion Matrix', fontsize=16, fontweight='bold')
    plt.ylabel('Actual', fontsize=12)
    plt.xlabel('Predicted', fontsize=12)
    
    plt.tight_layout()
    plt.show()


def plot_sentiment_analysis(news_df, figsize=(15, 10)):
    """
    Plot comprehensive sentiment analysis visualization.
    
    Args:
        news_df (pd.DataFrame): News dataframe with sentiment analysis
        figsize (tuple): Figure size
    """
    fig, axes = plt.subplots(2, 2, figsize=figsize)
    
    # 1. Sentiment Distribution
    sentiment_counts = news_df['Sentiment'].value_counts()
    colors = ['red', 'green', 'gray']
    axes[0, 0].bar(sentiment_counts.index, sentiment_counts.values, color=colors, alpha=0.8)
    axes[0, 0].set_title('News Sentiment Distribution', fontsize=14, fontweight='bold')
    axes[0, 0].set_ylabel('Count')
    
    # Add percentage labels
    total_news = len(news_df)
    for i, (sentiment, count) in enumerate(sentiment_counts.items()):
        axes[0, 0].text(i, count + total_news*0.01, f'{count}\n({count/total_news*100:.1f}%)', 
                       ha='center', va='bottom', fontweight='bold')
    
    # 2. Polarity Score Distribution
    axes[0, 1].hist(news_df['Polarity'], bins=30, alpha=0.7, color='blue', edgecolor='black')
    axes[0, 1].axvline(news_df['Polarity'].mean(), color='red', linestyle='--', linewidth=2, 
                      label=f'Mean: {news_df["Polarity"].mean():.3f}')
    axes[0, 1].set_title('Polarity Score Distribution', fontsize=14, fontweight='bold')
    axes[0, 1].set_xlabel('Polarity Score')
    axes[0, 1].set_ylabel('Frequency')
    axes[0, 1].legend()
    
    # 3. Sentiment Over Time (if Date column available)
    if 'Date' in news_df.columns:
        daily_sentiment = news_df.groupby('Date')['Polarity'].mean()
        axes[1, 0].plot(daily_sentiment.index, daily_sentiment.values, linewidth=2)
        axes[1, 0].set_title('Average Daily Sentiment', fontsize=14, fontweight='bold')
        axes[1, 0].set_xlabel('Date')
        axes[1, 0].set_ylabel('Average Polarity')
        axes[1, 0].tick_params(axis='x', rotation=45)
        axes[1, 0].grid(True, alpha=0.3)
    else:
        axes[1, 0].text(0.5, 0.5, 'Date information\nnot available', 
                       ha='center', va='center', fontsize=12)
        axes[1, 0].set_title('Sentiment Over Time', fontsize=14, fontweight='bold')
    
    # 4. Subjectivity vs Polarity
    scatter = axes[1, 1].scatter(news_df['Polarity'], news_df['Subjectivity'], 
                               c=news_df['Sentiment_Label'], cmap='RdYlGn', alpha=0.6)
    axes[1, 1].set_title('Subjectivity vs Polarity', fontsize=14, fontweight='bold')
    axes[1, 1].set_xlabel('Polarity')
    axes[1, 1].set_ylabel('Subjectivity')
    
    # Add colorbar
    cbar = plt.colorbar(scatter, ax=axes[1, 1])
    cbar.set_label('Sentiment (0=Neg, 1=Pos, 2=Neu)')
    
    plt.tight_layout()
    plt.show()


def plot_trading_strategy_comparison(trading_results, figsize=(15, 10)):
    """
    Plot comprehensive trading strategy comparison.
    
    Args:
        trading_results (dict): Dictionary of trading strategy results
        figsize (tuple): Figure size
    """
    fig, axes = plt.subplots(2, 2, figsize=figsize)
    
    strategy_names = list(trading_results.keys())
    
    # 1. Total Returns Comparison
    returns = [trading_results[strategy]['total_return'] * 100 for strategy in strategy_names]
    colors = ['red' if r < 0 else 'green' for r in returns]
    
    bars = axes[0, 0].bar(strategy_names, returns, color=colors, alpha=0.8)
    axes[0, 0].set_title('Total Returns Comparison', fontsize=14, fontweight='bold')
    axes[0, 0].set_ylabel('Return (%)')
    axes[0, 0].axhline(y=0, color='black', linestyle='--', alpha=0.5)
    
    # Add value labels
    for bar, ret in zip(bars, returns):
        axes[0, 0].text(bar.get_x() + bar.get_width()/2, 
                       bar.get_height() + (1 if ret >= 0 else -2),
                       f'{ret:.1f}%', ha='center', 
                       va='bottom' if ret >= 0 else 'top', fontweight='bold')
    
    # 2. Cumulative Returns Over Time
    for strategy in strategy_names:
        if 'capital_history' in trading_results[strategy]:
            capital_history = trading_results[strategy]['capital_history']
            initial_capital = capital_history[0]
            cumulative_returns = [(c / initial_capital - 1) * 100 for c in capital_history]
            axes[0, 1].plot(cumulative_returns, label=strategy, linewidth=2)
    
    axes[0, 1].set_title('Cumulative Returns Over Time', fontsize=14, fontweight='bold')
    axes[0, 1].set_xlabel('Days')
    axes[0, 1].set_ylabel('Cumulative Return (%)')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # 3. Risk-Return Scatter
    risk_return_data = []
    for strategy in strategy_names:
        if 'daily_returns' in trading_results[strategy]:
            daily_returns = np.array(trading_results[strategy]['daily_returns'])
            total_return = trading_results[strategy]['total_return'] * 100
            volatility = np.std(daily_returns) * np.sqrt(252) * 100
            risk_return_data.append((volatility, total_return, strategy))
    
    if risk_return_data:
        risks, returns, labels = zip(*risk_return_data)
        scatter = axes[1, 0].scatter(risks, returns, s=100, alpha=0.8)
        
        for i, label in enumerate(labels):
            axes[1, 0].annotate(label, (risks[i], returns[i]), 
                              xytext=(5, 5), textcoords='offset points', fontweight='bold')
        
        axes[1, 0].set_title('Risk-Return Profile', fontsize=14, fontweight='bold')
        axes[1, 0].set_xlabel('Volatility (%)')
        axes[1, 0].set_ylabel('Return (%)')
        axes[1, 0].grid(True, alpha=0.3)
    
    # 4. Drawdown Comparison
    for strategy in strategy_names:
        if 'daily_returns' in trading_results[strategy]:
            daily_returns = np.array(trading_results[strategy]['daily_returns'])
            cumulative = (1 + daily_returns).cumprod()
            running_max = np.maximum.accumulate(cumulative)
            drawdown = (cumulative - running_max) / running_max * 100
            axes[1, 1].fill_between(range(len(drawdown)), drawdown, 0, 
                                   alpha=0.6, label=strategy)
    
    axes[1, 1].set_title('Drawdown Comparison', fontsize=14, fontweight='bold')
    axes[1, 1].set_xlabel('Days')
    axes[1, 1].set_ylabel('Drawdown (%)')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()


def create_interactive_stock_chart(df, price_col='Close', prediction_col=None, 
                                 sentiment_col=None, title="Interactive Stock Chart"):
    """
    Create interactive stock price chart with Plotly.
    
    Args:
        df (pd.DataFrame): Stock data with Date column
        price_col (str): Column name for stock prices
        prediction_col (str): Column name for predictions (optional)
        sentiment_col (str): Column name for sentiment data (optional)
        title (str): Chart title
    """
    # Create subplot with secondary y-axis if sentiment data is provided
    if sentiment_col:
        fig = make_subplots(rows=2, cols=1, shared_xaxis=True,
                          subplot_titles=('Stock Price', 'Sentiment'),
                          vertical_spacing=0.1)
        
        # Add sentiment plot
        fig.add_trace(
            go.Scatter(x=df['Date'], y=df[sentiment_col], 
                      name='Sentiment', line=dict(color='orange')),
            row=2, col=1
        )
    else:
        fig = go.Figure()
    
    # Add stock price
    fig.add_trace(
        go.Scatter(x=df['Date'], y=df[price_col], 
                  name='Actual Price', line=dict(color='blue', width=2))
    )
    
    # Add predictions if available
    if prediction_col and prediction_col in df.columns:
        fig.add_trace(
            go.Scatter(x=df['Date'], y=df[prediction_col], 
                      name='Predicted Price', line=dict(color='red', width=2, dash='dash'))
        )
    
    # Update layout
    fig.update_layout(
        title=title,
        xaxis_title="Date",
        yaxis_title="Price",
        hovermode='x unified',
        height=600 if sentiment_col else 400
    )
    
    return fig


def plot_feature_importance_detailed(feature_importance_df, top_n=15, figsize=(12, 8)):
    """
    Plot detailed feature importance analysis.
    
    Args:
        feature_importance_df (pd.DataFrame): Feature importance dataframe
        top_n (int): Number of top features to show
        figsize (tuple): Figure size
    """
    # Select top features
    top_features = feature_importance_df.head(top_n)
    
    fig, axes = plt.subplots(1, 2, figsize=figsize)
    
    # 1. Horizontal bar chart
    axes[0].barh(range(len(top_features)), top_features['importance'], alpha=0.8)
    axes[0].set_yticks(range(len(top_features)))
    axes[0].set_yticklabels(top_features['feature'])
    axes[0].set_xlabel('Importance')
    axes[0].set_title(f'Top {top_n} Feature Importance', fontsize=14, fontweight='bold')
    axes[0].invert_yaxis()
    axes[0].grid(True, alpha=0.3, axis='x')
    
    # 2. Cumulative importance
    cumulative_importance = top_features['importance'].cumsum() / top_features['importance'].sum()
    axes[1].plot(range(1, len(top_features) + 1), cumulative_importance, 
                marker='o', linewidth=2, markersize=6)
    axes[1].axhline(y=0.8, color='red', linestyle='--', alpha=0.7, label='80% Threshold')
    axes[1].set_xlabel('Number of Features')
    axes[1].set_ylabel('Cumulative Importance')
    axes[1].set_title('Cumulative Feature Importance', fontsize=14, fontweight='bold')
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()
    
    plt.tight_layout()
    plt.show()
    
    # Print feature categories analysis
    if 'feature' in feature_importance_df.columns:
        print("\n=== Feature Category Analysis ===\")
        
        # Categorize features
        sentiment_features = feature_importance_df[
            feature_importance_df['feature'].str.contains('sentiment|polarity|positive|negative|neutral|news', case=False, na=False)
        ]
        technical_features = feature_importance_df[
            ~feature_importance_df['feature'].str.contains('sentiment|polarity|positive|negative|neutral|news', case=False, na=False)
        ]
        
        sentiment_importance = sentiment_features['importance'].sum()
        technical_importance = technical_features['importance'].sum()
        total_importance = sentiment_importance + technical_importance
        
        if total_importance > 0:
            print(f"Sentiment Features: {sentiment_importance:.4f} ({sentiment_importance/total_importance*100:.1f}%)")
            print(f"Technical Features: {technical_importance:.4f} ({technical_importance/total_importance*100:.1f}%)")


def create_performance_dashboard(model_results, trading_results, news_df=None):
    """
    Create comprehensive performance dashboard.
    
    Args:
        model_results (dict): Model evaluation results
        trading_results (dict): Trading simulation results
        news_df (pd.DataFrame): News dataframe (optional)
    """
    # Set up the dashboard layout
    fig_height = 20 if news_df is not None else 15
    fig, axes = plt.subplots(4 if news_df is not None else 3, 2, figsize=(16, fig_height))
    
    # 1. Model Accuracy Comparison
    model_names = list(model_results.keys())
    accuracies = [model_results[name].get('accuracy', 0) for name in model_names]
    
    bars = axes[0, 0].bar(model_names, accuracies, alpha=0.8, color=['blue', 'green'])
    axes[0, 0].set_title('Model Accuracy Comparison', fontsize=14, fontweight='bold')
    axes[0, 0].set_ylabel('Accuracy')
    axes[0, 0].set_ylim(0, 1)
    
    for bar, acc in zip(bars, accuracies):
        axes[0, 0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02, 
                       f'{acc:.3f}', ha='center', va='bottom', fontweight='bold')
    
    # 2. Trading Returns Comparison
    strategy_names = list(trading_results.keys())
    returns = [trading_results[strategy]['total_return'] * 100 for strategy in strategy_names]
    colors = ['red' if r < 0 else 'green' for r in returns]
    
    bars = axes[0, 1].bar(strategy_names, returns, color=colors, alpha=0.8)
    axes[0, 1].set_title('Trading Strategy Returns', fontsize=14, fontweight='bold')
    axes[0, 1].set_ylabel('Return (%)')
    axes[0, 1].axhline(y=0, color='black', linestyle='--', alpha=0.5)
    
    for bar, ret in zip(bars, returns):
        axes[0, 1].text(bar.get_x() + bar.get_width()/2, 
                       bar.get_height() + (1 if ret >= 0 else -2),
                       f'{ret:.1f}%', ha='center', 
                       va='bottom' if ret >= 0 else 'top', fontweight='bold')
    
    # 3. Cumulative Returns
    for strategy in strategy_names:
        if 'capital_history' in trading_results[strategy]:
            capital_history = trading_results[strategy]['capital_history']
            initial_capital = capital_history[0]
            cumulative_returns = [(c / initial_capital - 1) * 100 for c in capital_history]
            axes[1, 0].plot(cumulative_returns, label=strategy, linewidth=2)
    
    axes[1, 0].set_title('Cumulative Returns Over Time', fontsize=14, fontweight='bold')
    axes[1, 0].set_xlabel('Days')
    axes[1, 0].set_ylabel('Cumulative Return (%)')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    # 4. Risk-Return Analysis
    risk_return_data = []
    for strategy in strategy_names:
        if 'daily_returns' in trading_results[strategy]:
            daily_returns = np.array(trading_results[strategy]['daily_returns'])
            total_return = trading_results[strategy]['total_return'] * 100
            volatility = np.std(daily_returns) * np.sqrt(252) * 100
            risk_return_data.append((volatility, total_return, strategy))
    
    if risk_return_data:
        risks, returns_scatter, labels = zip(*risk_return_data)
        axes[1, 1].scatter(risks, returns_scatter, s=100, alpha=0.8)
        
        for i, label in enumerate(labels):
            axes[1, 1].annotate(label, (risks[i], returns_scatter[i]), 
                              xytext=(5, 5), textcoords='offset points', fontweight='bold')
        
        axes[1, 1].set_title('Risk-Return Profile', fontsize=14, fontweight='bold')
        axes[1, 1].set_xlabel('Volatility (%)')
        axes[1, 1].set_ylabel('Return (%)')
        axes[1, 1].grid(True, alpha=0.3)
    
    # 5. Performance Metrics Table (as text)
    metrics_text = "PERFORMANCE SUMMARY\\n" + "="*30 + "\\n"
    
    best_model = max(model_results.keys(), key=lambda k: model_results[k].get('accuracy', 0))
    best_accuracy = model_results[best_model].get('accuracy', 0)
    
    best_strategy = max(trading_results.keys(), key=lambda k: trading_results[k]['total_return'])
    best_return = trading_results[best_strategy]['total_return']
    
    metrics_text += f"Best Model: {best_model}\\n"
    metrics_text += f"Accuracy: {best_accuracy:.1%}\\n\\n"
    metrics_text += f"Best Strategy: {best_strategy}\\n"
    metrics_text += f"Return: {best_return:.1%}\\n\\n"
    
    # Resume validation
    metrics_text += "RESUME VALIDATION\\n" + "-"*20 + "\\n"
    if best_accuracy >= 0.90:
        metrics_text += "✅ 90% accuracy: ACHIEVED\\n"
    else:
        metrics_text += f"📊 Accuracy: {best_accuracy:.1%} (Target: 90%)\\n"
    
    if best_return >= 0.10:
        metrics_text += "✅ 10% return improvement: ACHIEVED"
    else:
        metrics_text += f"📊 Return: {best_return:.1%} (Target: 10%)"
    
    axes[2, 0].text(0.1, 0.5, metrics_text, transform=axes[2, 0].transAxes, 
                   fontsize=12, verticalalignment='center', fontfamily='monospace')
    axes[2, 0].set_title('Performance Summary', fontsize=14, fontweight='bold')
    axes[2, 0].axis('off')
    
    # 6. Model Comparison Radar Chart (simplified as bar chart)
    metrics_to_compare = ['accuracy', 'precision', 'recall', 'f1']
    available_metrics = [m for m in metrics_to_compare if m in model_results[best_model]]
    
    if available_metrics:
        metric_values = [model_results[best_model][metric] for metric in available_metrics]
        axes[2, 1].bar(available_metrics, metric_values, alpha=0.8, color='skyblue')
        axes[2, 1].set_title(f'{best_model} - Detailed Metrics', fontsize=14, fontweight='bold')
        axes[2, 1].set_ylabel('Score')
        axes[2, 1].set_ylim(0, 1)
        
        for i, (metric, value) in enumerate(zip(available_metrics, metric_values)):
            axes[2, 1].text(i, value + 0.02, f'{value:.3f}', 
                           ha='center', va='bottom', fontweight='bold')
    
    # 7. Sentiment Analysis (if news data provided)
    if news_df is not None and 'Sentiment' in news_df.columns:
        sentiment_counts = news_df['Sentiment'].value_counts()
        colors = ['red', 'green', 'gray']
        axes[3, 0].pie(sentiment_counts.values, labels=sentiment_counts.index, 
                      colors=colors, autopct='%1.1f%%', startangle=90)
        axes[3, 0].set_title('News Sentiment Distribution', fontsize=14, fontweight='bold')
        
        # Sentiment over time
        if 'Date' in news_df.columns and 'Polarity' in news_df.columns:
            daily_sentiment = news_df.groupby('Date')['Polarity'].mean()
            axes[3, 1].plot(daily_sentiment.index, daily_sentiment.values, linewidth=2)
            axes[3, 1].set_title('Average Daily Sentiment', fontsize=14, fontweight='bold')
            axes[3, 1].set_xlabel('Date')
            axes[3, 1].set_ylabel('Average Polarity')
            axes[3, 1].tick_params(axis='x', rotation=45)
            axes[3, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()


def save_all_plots(model_results, trading_results, news_df=None, output_dir='plots'):
    """
    Save all visualization plots to files.
    
    Args:
        model_results (dict): Model evaluation results
        trading_results (dict): Trading simulation results
        news_df (pd.DataFrame): News dataframe (optional)
        output_dir (str): Output directory for plots
    """
    import os
    
    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)
    
    # Save performance dashboard
    create_performance_dashboard(model_results, trading_results, news_df)
    plt.savefig(f'{output_dir}/performance_dashboard.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # Save model comparison
    plot_model_performance_comparison(model_results)
    plt.savefig(f'{output_dir}/model_comparison.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # Save trading strategy comparison
    plot_trading_strategy_comparison(trading_results)
    plt.savefig(f'{output_dir}/trading_comparison.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # Save sentiment analysis if available
    if news_df is not None:
        plot_sentiment_analysis(news_df)
        plt.savefig(f'{output_dir}/sentiment_analysis.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    print(f"All plots saved to {output_dir}/ directory")
