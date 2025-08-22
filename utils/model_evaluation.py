"""
Model evaluation utilities for stock prediction project.

This module contains functions for:
- Model performance evaluation
- Metrics calculation
- Cross-validation
- Model comparison
"""

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    mean_absolute_error, mean_squared_error, r2_score,
    classification_report, confusion_matrix, roc_auc_score,
    roc_curve, precision_recall_curve
)
from sklearn.model_selection import cross_val_score, TimeSeriesSplit
import matplotlib.pyplot as plt
import seaborn as sns


class ModelEvaluator:
    """
    Comprehensive model evaluation for both regression and classification tasks.
    """
    
    def __init__(self):
        self.results = {}
    
    def evaluate_regression_model(self, y_true, y_pred, model_name="Model"):
        """
        Evaluate regression model performance.
        
        Args:
            y_true (array-like): True values
            y_pred (array-like): Predicted values
            model_name (str): Name of the model
            
        Returns:
            dict: Dictionary containing evaluation metrics
        """
        metrics = {
            'model_name': model_name,
            'mae': mean_absolute_error(y_true, y_pred),
            'mse': mean_squared_error(y_true, y_pred),
            'rmse': np.sqrt(mean_squared_error(y_true, y_pred)),
            'r2': r2_score(y_true, y_pred),
            'mape': np.mean(np.abs((y_true - y_pred) / y_true)) * 100
        }
        
        self.results[model_name] = metrics
        return metrics
    
    def evaluate_classification_model(self, y_true, y_pred, y_pred_proba=None, model_name="Model"):
        """
        Evaluate classification model performance.
        
        Args:
            y_true (array-like): True labels
            y_pred (array-like): Predicted labels
            y_pred_proba (array-like): Predicted probabilities (optional)
            model_name (str): Name of the model
            
        Returns:
            dict: Dictionary containing evaluation metrics
        """
        metrics = {
            'model_name': model_name,
            'accuracy': accuracy_score(y_true, y_pred),
            'precision': precision_score(y_true, y_pred, average='weighted'),
            'recall': recall_score(y_true, y_pred, average='weighted'),
            'f1': f1_score(y_true, y_pred, average='weighted')
        }
        
        # Add AUC if probabilities are provided
        if y_pred_proba is not None:
            if len(np.unique(y_true)) == 2:  # Binary classification
                metrics['auc'] = roc_auc_score(y_true, y_pred_proba)
            else:  # Multi-class classification
                metrics['auc'] = roc_auc_score(y_true, y_pred_proba, multi_class='ovr')
        
        self.results[model_name] = metrics
        return metrics
    
    def compare_models(self):
        """
        Compare all evaluated models.
        
        Returns:
            pd.DataFrame: Comparison table of all models
        """
        if not self.results:
            print("No models have been evaluated yet.")
            return None
        
        comparison_df = pd.DataFrame(self.results).T
        return comparison_df.round(4)
    
    def plot_regression_results(self, y_true, y_pred, model_name="Model"):
        """
        Plot regression model results.
        
        Args:
            y_true (array-like): True values
            y_pred (array-like): Predicted values
            model_name (str): Name of the model
        """
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        
        # Predicted vs Actual scatter plot
        axes[0].scatter(y_true, y_pred, alpha=0.6, color='blue')
        axes[0].plot([y_true.min(), y_true.max()], [y_true.min(), y_true.max()], 'r--', lw=2)
        axes[0].set_xlabel('Actual Values')
        axes[0].set_ylabel('Predicted Values')
        axes[0].set_title(f'{model_name}: Predicted vs Actual')
        axes[0].grid(True, alpha=0.3)
        
        # Residuals plot
        residuals = y_true - y_pred
        axes[1].scatter(y_pred, residuals, alpha=0.6, color='green')
        axes[1].axhline(y=0, color='r', linestyle='--')
        axes[1].set_xlabel('Predicted Values')
        axes[1].set_ylabel('Residuals')
        axes[1].set_title(f'{model_name}: Residuals Plot')
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
    
    def plot_classification_results(self, y_true, y_pred, y_pred_proba=None, model_name="Model"):
        """
        Plot classification model results.
        
        Args:
            y_true (array-like): True labels
            y_pred (array-like): Predicted labels
            y_pred_proba (array-like): Predicted probabilities (optional)
            model_name (str): Name of the model
        """
        # Determine number of subplots based on available data
        n_plots = 2 if y_pred_proba is None else 3
        fig, axes = plt.subplots(1, n_plots, figsize=(5*n_plots, 5))
        
        if n_plots == 2:
            axes = [axes[0], axes[1]]
        else:
            axes = [axes[0], axes[1], axes[2]]
        
        # Confusion Matrix
        cm = confusion_matrix(y_true, y_pred)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[0])
        axes[0].set_title(f'{model_name}: Confusion Matrix')
        axes[0].set_ylabel('Actual')
        axes[0].set_xlabel('Predicted')
        
        # Classification Report Heatmap
        report = classification_report(y_true, y_pred, output_dict=True)
        report_df = pd.DataFrame(report).iloc[:-1, :].T
        sns.heatmap(report_df.iloc[:-1, :-1], annot=True, cmap='Blues', ax=axes[1])
        axes[1].set_title(f'{model_name}: Classification Report')
        
        # ROC Curve (if probabilities available)
        if y_pred_proba is not None and len(np.unique(y_true)) == 2:
            fpr, tpr, _ = roc_curve(y_true, y_pred_proba)
            auc = roc_auc_score(y_true, y_pred_proba)
            
            axes[2].plot(fpr, tpr, color='darkorange', lw=2, 
                        label=f'ROC curve (AUC = {auc:.3f})')
            axes[2].plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
            axes[2].set_xlim([0.0, 1.0])
            axes[2].set_ylim([0.0, 1.05])
            axes[2].set_xlabel('False Positive Rate')
            axes[2].set_ylabel('True Positive Rate')
            axes[2].set_title(f'{model_name}: ROC Curve')
            axes[2].legend(loc="lower right")
            axes[2].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
    
    def cross_validate_model(self, model, X, y, cv=5, scoring='accuracy'):
        """
        Perform cross-validation on a model.
        
        Args:
            model: Sklearn-compatible model
            X (array-like): Features
            y (array-like): Target
            cv (int or cv object): Cross-validation strategy
            scoring (str): Scoring metric
            
        Returns:
            dict: Cross-validation results
        """
        if isinstance(cv, int):
            # Use TimeSeriesSplit for time series data
            cv = TimeSeriesSplit(n_splits=cv)
        
        scores = cross_val_score(model, X, y, cv=cv, scoring=scoring)
        
        cv_results = {
            'mean_score': scores.mean(),
            'std_score': scores.std(),
            'scores': scores
        }
        
        return cv_results
    
    def feature_importance_analysis(self, model, feature_names, top_n=10):
        """
        Analyze and visualize feature importance.
        
        Args:
            model: Trained model with feature_importances_ attribute
            feature_names (list): List of feature names
            top_n (int): Number of top features to display
            
        Returns:
            pd.DataFrame: Feature importance dataframe
        """
        if not hasattr(model, 'feature_importances_'):
            print("Model does not have feature_importances_ attribute.")
            return None
        
        # Create feature importance dataframe
        importance_df = pd.DataFrame({
            'feature': feature_names,
            'importance': model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        # Plot top features
        plt.figure(figsize=(10, 6))
        top_features = importance_df.head(top_n)
        
        plt.barh(range(len(top_features)), top_features['importance'])
        plt.yticks(range(len(top_features)), top_features['feature'])
        plt.xlabel('Feature Importance')
        plt.title(f'Top {top_n} Most Important Features')
        plt.gca().invert_yaxis()
        plt.tight_layout()
        plt.show()
        
        return importance_df
    
    def prediction_confidence_analysis(self, y_true, y_pred, y_pred_proba, confidence_thresholds=[0.3, 0.7]):
        """
        Analyze model predictions by confidence levels.
        
        Args:
            y_true (array-like): True labels
            y_pred (array-like): Predicted labels
            y_pred_proba (array-like): Predicted probabilities
            confidence_thresholds (list): Thresholds for confidence analysis
            
        Returns:
            dict: Confidence analysis results
        """
        if len(confidence_thresholds) != 2:
            raise ValueError("confidence_thresholds must contain exactly 2 values")
        
        low_threshold, high_threshold = confidence_thresholds
        
        # Categorize predictions by confidence
        high_confidence_mask = (y_pred_proba > high_threshold) | (y_pred_proba < (1 - high_threshold))
        low_confidence_mask = (y_pred_proba > low_threshold) & (y_pred_proba < (1 - low_threshold))
        medium_confidence_mask = ~(high_confidence_mask | low_confidence_mask)
        
        results = {}
        
        for mask, category in [(high_confidence_mask, 'high'), 
                              (medium_confidence_mask, 'medium'),
                              (low_confidence_mask, 'low')]:
            if mask.sum() > 0:
                subset_accuracy = accuracy_score(y_true[mask], y_pred[mask])
                results[f'{category}_confidence'] = {
                    'count': mask.sum(),
                    'percentage': mask.mean() * 100,
                    'accuracy': subset_accuracy
                }
            else:
                results[f'{category}_confidence'] = {
                    'count': 0,
                    'percentage': 0,
                    'accuracy': 0
                }
        
        return results


def calculate_financial_metrics(returns, benchmark_returns=None):
    """
    Calculate financial performance metrics.
    
    Args:
        returns (array-like): Strategy returns
        benchmark_returns (array-like): Benchmark returns (optional)
        
    Returns:
        dict: Financial metrics
    """
    returns = np.array(returns)
    
    # Basic metrics
    total_return = (1 + returns).prod() - 1
    annualized_return = (1 + total_return) ** (252 / len(returns)) - 1
    volatility = returns.std() * np.sqrt(252)
    
    # Risk metrics
    max_drawdown = calculate_max_drawdown(returns)
    var_95 = np.percentile(returns, 5)
    
    # Risk-adjusted metrics
    sharpe_ratio = (annualized_return - 0.02) / volatility if volatility > 0 else 0  # Assuming 2% risk-free rate
    
    metrics = {
        'total_return': total_return,
        'annualized_return': annualized_return,
        'volatility': volatility,
        'sharpe_ratio': sharpe_ratio,
        'max_drawdown': max_drawdown,
        'var_95': var_95
    }
    
    # Add benchmark comparison if provided
    if benchmark_returns is not None:
        benchmark_returns = np.array(benchmark_returns)
        benchmark_total_return = (1 + benchmark_returns).prod() - 1
        excess_return = total_return - benchmark_total_return
        
        # Information ratio
        tracking_error = (returns - benchmark_returns).std() * np.sqrt(252)
        information_ratio = excess_return / tracking_error if tracking_error > 0 else 0
        
        metrics.update({
            'benchmark_return': benchmark_total_return,
            'excess_return': excess_return,
            'tracking_error': tracking_error,
            'information_ratio': information_ratio
        })
    
    return metrics


def calculate_max_drawdown(returns):
    """
    Calculate maximum drawdown from returns.
    
    Args:
        returns (array-like): Returns series
        
    Returns:
        float: Maximum drawdown
    """
    cumulative = (1 + returns).cumprod()
    running_max = cumulative.expanding().max()
    drawdown = (cumulative - running_max) / running_max
    return drawdown.min()


def print_model_summary(metrics, model_name="Model"):
    """
    Print a formatted summary of model performance.
    
    Args:
        metrics (dict): Model evaluation metrics
        model_name (str): Name of the model
    """
    print(f"\n{'='*50}")
    print(f"{model_name.upper()} PERFORMANCE SUMMARY")
    print(f"{'='*50}")
    
    # Classification metrics
    if 'accuracy' in metrics:
        print(f"Accuracy:     {metrics['accuracy']:.4f} ({metrics['accuracy']*100:.1f}%)")
        print(f"Precision:    {metrics['precision']:.4f}")
        print(f"Recall:       {metrics['recall']:.4f}")
        print(f"F1-Score:     {metrics['f1']:.4f}")
        if 'auc' in metrics:
            print(f"AUC-ROC:      {metrics['auc']:.4f}")
    
    # Regression metrics
    if 'mae' in metrics:
        print(f"MAE:          {metrics['mae']:.6f}")
        print(f"RMSE:         {metrics['rmse']:.6f}")
        print(f"R² Score:     {metrics['r2']:.4f}")
        print(f"MAPE:         {metrics['mape']:.2f}%")
    
    print(f"{'='*50}")


def validate_resume_claims(model_results, trading_results, targets={'accuracy': 0.90, 'return_improvement': 0.10}):
    """
    Validate claims made in resume against actual model performance.
    
    Args:
        model_results (dict): Model evaluation results
        trading_results (dict): Trading simulation results
        targets (dict): Target performance metrics
        
    Returns:
        dict: Validation results
    """
    validation = {
        'accuracy_achieved': False,
        'return_improvement_achieved': False,
        'summary': {}
    }
    
    # Check accuracy target
    if 'accuracy' in model_results:
        accuracy = model_results['accuracy']
        validation['accuracy_achieved'] = accuracy >= targets['accuracy']
        validation['summary']['accuracy'] = {
            'actual': accuracy,
            'target': targets['accuracy'],
            'achieved': validation['accuracy_achieved']
        }
    
    # Check return improvement target
    if 'binary_strategy' in trading_results and 'buy_hold' in trading_results:
        strategy_return = trading_results['binary_strategy']['total_return']
        benchmark_return = trading_results['buy_hold']['total_return']
        improvement = strategy_return - benchmark_return
        
        validation['return_improvement_achieved'] = improvement >= targets['return_improvement']
        validation['summary']['return_improvement'] = {
            'actual': improvement,
            'target': targets['return_improvement'],
            'achieved': validation['return_improvement_achieved']
        }
    
    # Print validation summary
    print("\n" + "="*60)
    print("RESUME CLAIMS VALIDATION")
    print("="*60)
    
    for metric, details in validation['summary'].items():
        status = "✅ ACHIEVED" if details['achieved'] else "❌ NOT ACHIEVED"
        print(f"{metric.upper()}: {status}")
        print(f"  Target: {details['target']*100:.1f}%")
        print(f"  Actual: {details['actual']*100:.1f}%")
        print()
    
    return validation
