"""
Trading simulation utilities for stock prediction project.

This module contains functions for:
- Trading strategy implementation
- Portfolio simulation
- Performance analysis
- Risk management
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from datetime import datetime, timedelta


class TradingSimulator:
    """
    Comprehensive trading strategy simulator.
    """
    
    def __init__(self, initial_capital=10000, transaction_cost=0.001):
        """
        Initialize trading simulator.
        
        Args:
            initial_capital (float): Starting capital
            transaction_cost (float): Transaction cost as percentage of trade value
        """
        self.initial_capital = initial_capital
        self.transaction_cost = transaction_cost
        self.results = {}
    
    def simulate_strategy(self, predictions, actual_returns, strategy_name="Strategy", 
                         probabilities=None, position_sizing='binary'):
        """
        Simulate trading strategy based on predictions.
        
        Args:
            predictions (array-like): Model predictions (0/1 for binary)
            actual_returns (array-like): Actual stock returns
            strategy_name (str): Name of the strategy
            probabilities (array-like): Prediction probabilities (optional)
            position_sizing (str): Position sizing method ('binary', 'probability', 'kelly')
            
        Returns:
            dict: Trading simulation results
        """
        predictions = np.array(predictions)
        actual_returns = np.array(actual_returns)
        
        # Ensure arrays have same length
        min_length = min(len(predictions), len(actual_returns))
        predictions = predictions[:min_length]
        actual_returns = actual_returns[:min_length]
        
        if probabilities is not None:
            probabilities = np.array(probabilities)[:min_length]
        
        # Initialize tracking variables
        capital = self.initial_capital
        positions = []
        daily_returns = []
        capital_history = [capital]
        
        for i in range(len(predictions)):
            # Determine position size based on strategy
            if position_sizing == 'binary':
                position = 1.0 if predictions[i] == 1 else 0.0
            elif position_sizing == 'probability' and probabilities is not None:
                position = probabilities[i]
            elif position_sizing == 'kelly' and probabilities is not None:
                # Kelly criterion for position sizing
                prob_win = probabilities[i]
                prob_loss = 1 - prob_win
                # Simplified Kelly: f = (bp - q) / b, where b=1 (assume 1:1 payoff)
                kelly_fraction = prob_win - prob_loss
                position = max(0, min(1, kelly_fraction))  # Constrain between 0 and 1
            else:
                position = 1.0 if predictions[i] == 1 else 0.0
            
            positions.append(position)
            
            # Calculate daily return with transaction costs
            gross_return = actual_returns[i] * position
            
            # Apply transaction costs (only when position changes)
            if i == 0 or positions[i] != positions[i-1]:
                transaction_cost_today = abs(position) * self.transaction_cost
            else:
                transaction_cost_today = 0
            
            net_return = gross_return - transaction_cost_today
            daily_returns.append(net_return)
            
            # Update capital
            capital *= (1 + net_return)
            capital_history.append(capital)
        
        # Calculate performance metrics
        total_return = (capital - self.initial_capital) / self.initial_capital
        
        results = {
            'strategy_name': strategy_name,
            'final_capital': capital,
            'total_return': total_return,
            'daily_returns': daily_returns,
            'positions': positions,
            'capital_history': capital_history,
            'position_sizing': position_sizing
        }
        
        self.results[strategy_name] = results
        return results
    
    def simulate_buy_hold(self, actual_returns, strategy_name="Buy & Hold"):
        """
        Simulate buy and hold strategy.
        
        Args:
            actual_returns (array-like): Actual stock returns
            strategy_name (str): Name of the strategy
            
        Returns:
            dict: Buy and hold simulation results
        """
        actual_returns = np.array(actual_returns)
        
        # Buy and hold: always fully invested
        capital = self.initial_capital
        daily_returns = actual_returns.tolist()
        capital_history = [capital]
        
        for ret in actual_returns:
            capital *= (1 + ret)
            capital_history.append(capital)
        
        total_return = (capital - self.initial_capital) / self.initial_capital
        
        results = {
            'strategy_name': strategy_name,
            'final_capital': capital,
            'total_return': total_return,
            'daily_returns': daily_returns,
            'positions': [1.0] * len(actual_returns),  # Always fully invested
            'capital_history': capital_history,
            'position_sizing': 'full'
        }
        
        self.results[strategy_name] = results
        return results
    
    def compare_strategies(self):
        """
        Compare all simulated strategies.
        
        Returns:
            pd.DataFrame: Strategy comparison table
        """
        if not self.results:
            print("No strategies have been simulated yet.")
            return None
        
        comparison_data = []
        
        for strategy_name, results in self.results.items():
            strategy_data = {
                'Strategy': strategy_name,
                'Final Capital': results['final_capital'],
                'Total Return (%)': results['total_return'] * 100,
                'Annualized Return (%)': self._calculate_annualized_return(results['daily_returns']) * 100,
                'Volatility (%)': np.std(results['daily_returns']) * np.sqrt(252) * 100,
                'Sharpe Ratio': self._calculate_sharpe_ratio(results['daily_returns']),
                'Max Drawdown (%)': self._calculate_max_drawdown(results['daily_returns']) * 100,
                'Win Rate (%)': self._calculate_win_rate(results['daily_returns']) * 100
            }
            comparison_data.append(strategy_data)
        
        comparison_df = pd.DataFrame(comparison_data)
        return comparison_df.round(2)
    
    def plot_performance(self, strategies=None, figsize=(12, 8)):
        """
        Plot performance comparison of strategies.
        
        Args:
            strategies (list): List of strategy names to plot (None for all)
            figsize (tuple): Figure size
        """
        if not self.results:
            print("No strategies have been simulated yet.")
            return
        
        if strategies is None:
            strategies = list(self.results.keys())
        
        fig, axes = plt.subplots(2, 2, figsize=figsize)
        
        # 1. Cumulative Returns
        ax1 = axes[0, 0]
        for strategy in strategies:
            if strategy in self.results:
                capital_history = self.results[strategy]['capital_history']
                cumulative_returns = [(c / self.initial_capital - 1) * 100 for c in capital_history]
                ax1.plot(cumulative_returns, label=strategy, linewidth=2)
        
        ax1.set_title('Cumulative Returns (%)')
        ax1.set_xlabel('Days')
        ax1.set_ylabel('Return (%)')\n        ax1.legend()\n        ax1.grid(True, alpha=0.3)\n        \n        # 2. Daily Returns Distribution\n        ax2 = axes[0, 1]\n        for strategy in strategies:\n            if strategy in self.results:\n                daily_returns = np.array(self.results[strategy]['daily_returns']) * 100\n                ax2.hist(daily_returns, alpha=0.6, bins=30, label=strategy)\n        \n        ax2.set_title('Daily Returns Distribution')\n        ax2.set_xlabel('Daily Return (%)')\n        ax2.set_ylabel('Frequency')\n        ax2.legend()\n        ax2.grid(True, alpha=0.3)\n        \n        # 3. Rolling Sharpe Ratio (30-day window)\n        ax3 = axes[1, 0]\n        for strategy in strategies:\n            if strategy in self.results:\n                daily_returns = np.array(self.results[strategy]['daily_returns'])\n                rolling_sharpe = self._calculate_rolling_sharpe(daily_returns, window=30)\n                ax3.plot(rolling_sharpe, label=strategy, linewidth=2)\n        \n        ax3.set_title('Rolling Sharpe Ratio (30-day)')\n        ax3.set_xlabel('Days')\n        ax3.set_ylabel('Sharpe Ratio')\n        ax3.legend()\n        ax3.grid(True, alpha=0.3)\n        \n        # 4. Drawdown\n        ax4 = axes[1, 1]\n        for strategy in strategies:\n            if strategy in self.results:\n                daily_returns = np.array(self.results[strategy]['daily_returns'])\n                drawdown = self._calculate_drawdown_series(daily_returns) * 100\n                ax4.fill_between(range(len(drawdown)), drawdown, 0, alpha=0.6, label=strategy)\n        \n        ax4.set_title('Drawdown (%)')\n        ax4.set_xlabel('Days')\n        ax4.set_ylabel('Drawdown (%)')\n        ax4.legend()\n        ax4.grid(True, alpha=0.3)\n        \n        plt.tight_layout()\n        plt.show()\n    \n    def _calculate_annualized_return(self, daily_returns):\n        \"\"\"Calculate annualized return.\"\"\"\n        daily_returns = np.array(daily_returns)\n        total_return = (1 + daily_returns).prod() - 1\n        n_days = len(daily_returns)\n        annualized_return = (1 + total_return) ** (252 / n_days) - 1\n        return annualized_return\n    \n    def _calculate_sharpe_ratio(self, daily_returns, risk_free_rate=0.02):\n        \"\"\"Calculate Sharpe ratio.\"\"\"\n        daily_returns = np.array(daily_returns)\n        excess_returns = daily_returns - (risk_free_rate / 252)\n        if np.std(excess_returns) == 0:\n            return 0\n        return np.mean(excess_returns) / np.std(excess_returns) * np.sqrt(252)\n    \n    def _calculate_max_drawdown(self, daily_returns):\n        \"\"\"Calculate maximum drawdown.\"\"\"\n        daily_returns = np.array(daily_returns)\n        cumulative = (1 + daily_returns).cumprod()\n        running_max = np.maximum.accumulate(cumulative)\n        drawdown = (cumulative - running_max) / running_max\n        return drawdown.min()\n    \n    def _calculate_drawdown_series(self, daily_returns):\n        \"\"\"Calculate drawdown series.\"\"\"\n        daily_returns = np.array(daily_returns)\n        cumulative = (1 + daily_returns).cumprod()\n        running_max = np.maximum.accumulate(cumulative)\n        drawdown = (cumulative - running_max) / running_max\n        return drawdown\n    \n    def _calculate_win_rate(self, daily_returns):\n        \"\"\"Calculate win rate (percentage of positive return days).\"\"\"\n        daily_returns = np.array(daily_returns)\n        return (daily_returns > 0).mean()\n    \n    def _calculate_rolling_sharpe(self, daily_returns, window=30, risk_free_rate=0.02):\n        \"\"\"Calculate rolling Sharpe ratio.\"\"\"\n        daily_returns = np.array(daily_returns)\n        rolling_sharpe = []\n        \n        for i in range(window, len(daily_returns) + 1):\n            window_returns = daily_returns[i-window:i]\n            excess_returns = window_returns - (risk_free_rate / 252)\n            if np.std(excess_returns) == 0:\n                sharpe = 0\n            else:\n                sharpe = np.mean(excess_returns) / np.std(excess_returns) * np.sqrt(252)\n            rolling_sharpe.append(sharpe)\n        \n        return rolling_sharpe\n\n\ndef analyze_trading_signals(predictions, probabilities, actual_returns, signal_threshold=0.6):\n    \"\"\"\n    Analyze the quality of trading signals.\n    \n    Args:\n        predictions (array-like): Binary predictions\n        probabilities (array-like): Prediction probabilities\n        actual_returns (array-like): Actual stock returns\n        signal_threshold (float): Threshold for strong signals\n        \n    Returns:\n        dict: Signal analysis results\n    \"\"\"\n    predictions = np.array(predictions)\n    probabilities = np.array(probabilities)\n    actual_returns = np.array(actual_returns)\n    \n    # Ensure same length\n    min_length = min(len(predictions), len(probabilities), len(actual_returns))\n    predictions = predictions[:min_length]\n    probabilities = probabilities[:min_length]\n    actual_returns = actual_returns[:min_length]\n    \n    # Analyze strong signals\n    strong_buy_signals = probabilities > signal_threshold\n    strong_sell_signals = probabilities < (1 - signal_threshold)\n    weak_signals = ~(strong_buy_signals | strong_sell_signals)\n    \n    results = {\n        'total_signals': len(predictions),\n        'strong_buy_signals': {\n            'count': strong_buy_signals.sum(),\n            'percentage': strong_buy_signals.mean() * 100,\n            'avg_return': actual_returns[strong_buy_signals].mean() if strong_buy_signals.sum() > 0 else 0,\n            'win_rate': (actual_returns[strong_buy_signals] > 0).mean() * 100 if strong_buy_signals.sum() > 0 else 0\n        },\n        'strong_sell_signals': {\n            'count': strong_sell_signals.sum(),\n            'percentage': strong_sell_signals.mean() * 100,\n            'avg_return': actual_returns[strong_sell_signals].mean() if strong_sell_signals.sum() > 0 else 0,\n            'win_rate': (actual_returns[strong_sell_signals] < 0).mean() * 100 if strong_sell_signals.sum() > 0 else 0\n        },\n        'weak_signals': {\n            'count': weak_signals.sum(),\n            'percentage': weak_signals.mean() * 100,\n            'avg_return': actual_returns[weak_signals].mean() if weak_signals.sum() > 0 else 0\n        }\n    }\n    \n    return results\n\n\ndef optimize_strategy_parameters(predictions, probabilities, actual_returns, \n                               parameter_grid=None):\n    \"\"\"\n    Optimize trading strategy parameters.\n    \n    Args:\n        predictions (array-like): Binary predictions\n        probabilities (array-like): Prediction probabilities  \n        actual_returns (array-like): Actual stock returns\n        parameter_grid (dict): Grid of parameters to test\n        \n    Returns:\n        dict: Optimization results\n    \"\"\"\n    if parameter_grid is None:\n        parameter_grid = {\n            'signal_threshold': [0.5, 0.6, 0.7, 0.8],\n            'position_sizing': ['binary', 'probability'],\n            'transaction_cost': [0.0, 0.001, 0.005]\n        }\n    \n    best_performance = -np.inf\n    best_params = None\n    results = []\n    \n    # Generate all parameter combinations\n    from itertools import product\n    param_combinations = list(product(*parameter_grid.values()))\n    param_names = list(parameter_grid.keys())\n    \n    for params in param_combinations:\n        param_dict = dict(zip(param_names, params))\n        \n        # Create simulator with current parameters\n        simulator = TradingSimulator(\n            transaction_cost=param_dict.get('transaction_cost', 0.001)\n        )\n        \n        # Apply signal threshold if specified\n        if 'signal_threshold' in param_dict:\n            threshold = param_dict['signal_threshold']\n            filtered_predictions = (probabilities > threshold).astype(int)\n        else:\n            filtered_predictions = predictions\n        \n        # Simulate strategy\n        strategy_results = simulator.simulate_strategy(\n            filtered_predictions, \n            actual_returns,\n            position_sizing=param_dict.get('position_sizing', 'binary'),\n            probabilities=probabilities\n        )\n        \n        # Calculate performance metric (Sharpe ratio)\n        sharpe_ratio = simulator._calculate_sharpe_ratio(strategy_results['daily_returns'])\n        \n        result = {\n            'parameters': param_dict,\n            'total_return': strategy_results['total_return'],\n            'sharpe_ratio': sharpe_ratio,\n            'max_drawdown': simulator._calculate_max_drawdown(strategy_results['daily_returns'])\n        }\n        \n        results.append(result)\n        \n        # Update best performance\n        if sharpe_ratio > best_performance:\n            best_performance = sharpe_ratio\n            best_params = param_dict\n    \n    return {\n        'best_parameters': best_params,\n        'best_sharpe_ratio': best_performance,\n        'all_results': results\n    }\n\n\ndef calculate_portfolio_metrics(strategy_results, benchmark_results=None):\n    \"\"\"\n    Calculate comprehensive portfolio performance metrics.\n    \n    Args:\n        strategy_results (dict): Strategy simulation results\n        benchmark_results (dict): Benchmark simulation results (optional)\n        \n    Returns:\n        dict: Portfolio performance metrics\n    \"\"\"\n    daily_returns = np.array(strategy_results['daily_returns'])\n    \n    # Basic metrics\n    total_return = strategy_results['total_return']\n    annualized_return = (1 + total_return) ** (252 / len(daily_returns)) - 1\n    volatility = np.std(daily_returns) * np.sqrt(252)\n    \n    # Risk metrics\n    max_drawdown = calculate_max_drawdown(daily_returns)\n    var_95 = np.percentile(daily_returns, 5)\n    cvar_95 = daily_returns[daily_returns <= var_95].mean()\n    \n    # Risk-adjusted metrics\n    sharpe_ratio = (annualized_return - 0.02) / volatility if volatility > 0 else 0\n    sortino_ratio = (annualized_return - 0.02) / (np.std(daily_returns[daily_returns < 0]) * np.sqrt(252)) \\\n                   if len(daily_returns[daily_returns < 0]) > 0 else 0\n    \n    # Trading metrics\n    win_rate = (daily_returns > 0).mean()\n    avg_win = daily_returns[daily_returns > 0].mean() if len(daily_returns[daily_returns > 0]) > 0 else 0\n    avg_loss = daily_returns[daily_returns < 0].mean() if len(daily_returns[daily_returns < 0]) > 0 else 0\n    profit_factor = abs(avg_win / avg_loss) if avg_loss != 0 else np.inf\n    \n    metrics = {\n        'total_return': total_return,\n        'annualized_return': annualized_return,\n        'volatility': volatility,\n        'sharpe_ratio': sharpe_ratio,\n        'sortino_ratio': sortino_ratio,\n        'max_drawdown': max_drawdown,\n        'var_95': var_95,\n        'cvar_95': cvar_95,\n        'win_rate': win_rate,\n        'avg_win': avg_win,\n        'avg_loss': avg_loss,\n        'profit_factor': profit_factor\n    }\n    \n    # Add benchmark comparison if provided\n    if benchmark_results is not None:\n        benchmark_returns = np.array(benchmark_results['daily_returns'])\n        benchmark_total_return = benchmark_results['total_return']\n        \n        excess_return = total_return - benchmark_total_return\n        tracking_error = np.std(daily_returns - benchmark_returns) * np.sqrt(252)\n        information_ratio = excess_return / tracking_error if tracking_error > 0 else 0\n        \n        # Beta calculation\n        covariance = np.cov(daily_returns, benchmark_returns)[0, 1]\n        benchmark_variance = np.var(benchmark_returns)\n        beta = covariance / benchmark_variance if benchmark_variance > 0 else 1\n        \n        metrics.update({\n            'excess_return': excess_return,\n            'tracking_error': tracking_error,\n            'information_ratio': information_ratio,\n            'beta': beta\n        })\n    \n    return metrics\n\n\ndef calculate_max_drawdown(returns):\n    \"\"\"\n    Calculate maximum drawdown from returns.\n    \n    Args:\n        returns (array-like): Returns series\n        \n    Returns:\n        float: Maximum drawdown\n    \"\"\"\n    returns = np.array(returns)\n    cumulative = (1 + returns).cumprod()\n    running_max = np.maximum.accumulate(cumulative)\n    drawdown = (cumulative - running_max) / running_max\n    return drawdown.min()
