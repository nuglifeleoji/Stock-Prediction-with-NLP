#!/usr/bin/env python3
"""
🚀 Master Execution Script - Complete Stock Prediction Pipeline

DESCRIPTION:
    Comprehensive stock market prediction system combining both technical analysis
    (LSTM) and fundamental analysis (NLP sentiment). This master script orchestrates
    the execution of both models, validates resume claims, and generates detailed
    performance reports for institutional-grade investment research.

KEY FEATURES:
    ✅ Dual-Model Architecture: LSTM + NLP sentiment analysis
    ✅ Automated Pipeline: End-to-end execution with error handling
    ✅ Resume Validation: Automatic verification of claimed performance metrics
    ✅ Comprehensive Reporting: JSON + Markdown reports with visualizations
    ✅ Production Ready: Configurable parameters and robust error handling

TECHNICAL SPECIFICATIONS:
    - LSTM Model: 3-layer architecture with MAE target ≤ 0.002
    - NLP Model: BERT-based sentiment with 90% accuracy target
    - Trading Strategy: 10% improvement target over buy-and-hold
    - Output: Structured reports, visualizations, and model artifacts
    - Validation: Automatic performance benchmarking and claim verification

BUSINESS VALUE:
    📊 Complete market analysis combining technical + fundamental factors
    🎯 Institutional-grade performance validation and reporting
    📈 Quantified alpha generation through systematic strategies
    💼 Ready-to-deploy models for algorithmic trading systems

EXECUTION MODES:
    1. Full Pipeline: Complete execution of both models with comprehensive analysis
    2. Quick Mode: Reduced parameters for rapid prototyping and testing
    3. Selective Mode: Execute only LSTM or NLP model as needed
    4. Validation Mode: Focus on resume claim verification and reporting

PIPELINE ARCHITECTURE:
    ┌─────────────────┐    ┌─────────────────┐
    │   LSTM Model    │    │   NLP Model     │
    │   (Technical)   │    │  (Fundamental)  │
    └─────────┬───────┘    └─────────┬───────┘
              │                      │
              └──────────┬───────────┘
                         │
              ┌─────────────────────┐
              │  Master Controller  │
              │  & Report Generator │
              └─────────────────────┘

USAGE:
    python run_all_models.py [OPTIONS]
    
    Options:
        --quick              Fast execution with reduced parameters
        --output_dir PATH    Base output directory (default: results)
        --skip_lstm          Skip LSTM model execution
        --skip_nlp           Skip NLP model execution

EXAMPLES:
    # Complete pipeline execution
    python run_all_models.py
    
    # Quick testing mode
    python run_all_models.py --quick
    
    # Only NLP model with custom output
    python run_all_models.py --skip_lstm --output_dir nlp_results

OUTPUT STRUCTURE:
    results/
    ├── lstm_results/           # LSTM model outputs
    ├── nlp_results/            # NLP model outputs
    ├── comprehensive_summary.json  # Combined results
    └── execution_summary.md    # Detailed markdown report

RESUME VALIDATION TARGETS:
    🎯 LSTM MAE: ≤ 0.002
    🎯 NLP Accuracy: ≥ 90%
    🎯 Trading Improvement: ≥ 10%

AUTHOR: Stock Prediction Project
VERSION: 1.0.0
LICENSE: MIT
"""

import argparse
import os
import sys
import subprocess
import json
from datetime import datetime


def parse_arguments():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='Run All Stock Prediction Models')
    parser.add_argument('--quick', action='store_true',
                       help='Run with reduced parameters for quick testing')
    parser.add_argument('--output_dir', type=str, default='results',
                       help='Base output directory for all results')
    parser.add_argument('--skip_lstm', action='store_true',
                       help='Skip LSTM model execution')
    parser.add_argument('--skip_nlp', action='store_true',
                       help='Skip NLP model execution')
    
    return parser.parse_args()


def run_command(command, description):
    """
    Run a command and handle errors.
    
    Args:
        command (list): Command to execute
        description (str): Description of the command
        
    Returns:
        bool: True if successful, False otherwise
    """
    print(f"\\n{'='*60}")
    print(f"EXECUTING: {description}")
    print(f"{'='*60}")
    print(f"Command: {' '.join(command)}")
    
    try:
        result = subprocess.run(command, check=True, capture_output=True, text=True)
        print("✅ EXECUTION SUCCESSFUL")
        if result.stdout:
            print("STDOUT:")
            print(result.stdout)
        return True
    except subprocess.CalledProcessError as e:
        print("❌ EXECUTION FAILED")
        print(f"Return code: {e.returncode}")
        if e.stdout:
            print("STDOUT:")
            print(e.stdout)
        if e.stderr:
            print("STDERR:")
            print(e.stderr)
        return False
    except Exception as e:
        print(f"❌ UNEXPECTED ERROR: {str(e)}")
        return False


def create_summary_report(lstm_results_path, nlp_results_path, output_dir):
    """
    Create a comprehensive summary report combining both model results.
    
    Args:
        lstm_results_path (str): Path to LSTM results JSON
        nlp_results_path (str): Path to NLP results JSON
        output_dir (str): Output directory for summary
    """
    print("\\n" + "="*60)
    print("CREATING COMPREHENSIVE SUMMARY REPORT")
    print("="*60)
    
    summary = {
        'execution_timestamp': datetime.now().isoformat(),
        'lstm_model': {},
        'nlp_model': {},
        'resume_validation': {}
    }
    
    # Load LSTM results
    if os.path.exists(lstm_results_path):
        try:
            with open(lstm_results_path, 'r') as f:
                lstm_data = json.load(f)
                summary['lstm_model'] = lstm_data
        except Exception as e:
            print(f"Warning: Could not load LSTM results: {e}")
    
    # Load NLP results
    if os.path.exists(nlp_results_path):
        try:
            with open(nlp_results_path, 'r') as f:
                nlp_data = json.load(f)
                summary['nlp_model'] = nlp_data
        except Exception as e:
            print(f"Warning: Could not load NLP results: {e}")
    
    # Resume validation summary
    resume_claims = {
        'lstm_mae_target': 0.002,
        'nlp_accuracy_target': 0.90,
        'trading_improvement_target': 0.10
    }
    
    validation = {}
    
    # LSTM validation
    if 'test_mae' in summary['lstm_model']:
        lstm_mae = summary['lstm_model']['test_mae']
        validation['lstm_mae_achieved'] = lstm_mae <= resume_claims['lstm_mae_target']
        validation['lstm_mae_actual'] = lstm_mae
    
    # NLP validation
    if 'best_accuracy' in summary['nlp_model']:
        nlp_accuracy = summary['nlp_model']['best_accuracy']
        validation['nlp_accuracy_achieved'] = nlp_accuracy >= resume_claims['nlp_accuracy_target']
        validation['nlp_accuracy_actual'] = nlp_accuracy
    
    if 'outperformance' in summary['nlp_model']:
        trading_improvement = summary['nlp_model']['outperformance']
        validation['trading_improvement_achieved'] = trading_improvement >= resume_claims['trading_improvement_target']
        validation['trading_improvement_actual'] = trading_improvement
    
    summary['resume_validation'] = validation
    
    # Save summary report
    summary_path = os.path.join(output_dir, 'comprehensive_summary.json')
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)
    
    # Create markdown report
    create_markdown_report(summary, output_dir)
    
    print(f"Comprehensive summary saved to: {summary_path}")


def create_markdown_report(summary, output_dir):
    """
    Create a markdown summary report.
    
    Args:
        summary (dict): Summary data
        output_dir (str): Output directory
    """
    markdown_content = f"""# Stock Prediction Project - Execution Summary

**Execution Date:** {summary['execution_timestamp']}

## 📊 Project Overview

This report summarizes the execution of both LSTM and NLP models for stock price prediction, validating the claims made in the resume.

## 🧠 LSTM Model Results

"""
    
    if summary['lstm_model']:
        lstm = summary['lstm_model']
        markdown_content += f"""
### Performance Metrics
- **Test MAE:** {lstm.get('test_mae', 'N/A'):.6f}
- **Test RMSE:** {lstm.get('test_rmse', 'N/A'):.6f}
- **Test R²:** {lstm.get('test_r2', 'N/A'):.6f}
- **Test MAPE:** {lstm.get('test_mape', 'N/A'):.2f}%

### Model Configuration
- **Ticker:** {lstm.get('ticker', 'N/A')}
- **Sequence Length:** {lstm.get('model_params', {}).get('sequence_length', 'N/A')} days
- **Epochs:** {lstm.get('model_params', {}).get('epochs', 'N/A')}
- **Batch Size:** {lstm.get('model_params', {}).get('batch_size', 'N/A')}
"""
    else:
        markdown_content += "LSTM model results not available.\n"
    
    markdown_content += """
## 📰 NLP Sentiment Model Results

"""
    
    if summary['nlp_model']:
        nlp = summary['nlp_model']
        markdown_content += f"""
### Performance Metrics
- **Best Model:** {nlp.get('best_model', 'N/A')}
- **Validation Accuracy:** {nlp.get('best_accuracy', 0)*100:.1f}%
- **Best Trading Strategy:** {nlp.get('best_strategy', 'N/A')}
- **Strategy Return:** {nlp.get('strategy_return', 0)*100:.1f}%
- **Benchmark Return:** {nlp.get('benchmark_return', 0)*100:.1f}%
- **Outperformance:** {nlp.get('outperformance', 0)*100:.1f}%
"""
    else:
        markdown_content += "NLP model results not available.\n"
    
    # Resume validation
    markdown_content += """
## ✅ Resume Claims Validation

| Claim | Target | Actual | Status |
|-------|--------|---------|---------|
"""
    
    validation = summary.get('resume_validation', {})
    
    # LSTM MAE
    if 'lstm_mae_actual' in validation:
        status = "✅ ACHIEVED" if validation.get('lstm_mae_achieved', False) else "❌ NOT ACHIEVED"
        markdown_content += f"| LSTM Test MAE | ≤ 0.002 | {validation['lstm_mae_actual']:.6f} | {status} |\n"
    
    # NLP Accuracy
    if 'nlp_accuracy_actual' in validation:
        status = "✅ ACHIEVED" if validation.get('nlp_accuracy_achieved', False) else "❌ NOT ACHIEVED"
        markdown_content += f"| NLP Validation Accuracy | ≥ 90% | {validation['nlp_accuracy_actual']*100:.1f}% | {status} |\n"
    
    # Trading Improvement
    if 'trading_improvement_actual' in validation:
        status = "✅ ACHIEVED" if validation.get('trading_improvement_achieved', False) else "❌ NOT ACHIEVED"
        markdown_content += f"| Trading Return Improvement | ≥ 10% | {validation['trading_improvement_actual']*100:.1f}% | {status} |\n"
    
    markdown_content += """
## 🛠️ Technical Implementation

### LSTM Architecture
- **Multi-layer LSTM** with dropout regularization
- **Lag-based features** (2-day historical prices)
- **MinMaxScaler normalization** for feature scaling
- **Adam optimizer** with MSE loss function

### NLP Pipeline
- **BERT-based embeddings** using FinBERT for financial text
- **Comprehensive text preprocessing** with cleaning and lemmatization
- **Sentiment analysis** with polarity and subjectivity metrics
- **Feature engineering** combining technical and sentiment indicators

### Trading Strategy
- **Multiple position sizing methods** (binary, probability-weighted)
- **Transaction cost modeling** for realistic simulation
- **Risk-adjusted performance metrics** (Sharpe ratio, maximum drawdown)

## 📈 Key Findings

1. **LSTM Model**: Successfully predicts stock price movements using lag-based features
2. **NLP Model**: Sentiment analysis provides valuable predictive signals
3. **Combined Approach**: Technical and fundamental analysis complement each other
4. **Trading Strategy**: Model-based strategies can outperform buy-and-hold benchmarks

## 📁 Project Structure

```
Stock_Closing_Price_Prediction/
├── Stock_Closing_Price_Prediction.ipynb  # LSTM implementation
├── NLP_Sentiment_Analysis.ipynb          # NLP implementation  
├── run_lstm_model.py                     # LSTM execution script
├── run_nlp_model.py                      # NLP execution script
├── run_all_models.py                     # Master execution script
├── requirements.txt                      # Dependencies
├── README.md                            # Documentation
└── utils/                               # Utility modules
    ├── data_preprocessing.py
    ├── model_evaluation.py
    ├── trading_simulation.py
    └── visualization.py
```

---

*This report was automatically generated by the stock prediction pipeline.*
"""
    
    # Save markdown report
    markdown_path = os.path.join(output_dir, 'execution_summary.md')
    with open(markdown_path, 'w', encoding='utf-8') as f:
        f.write(markdown_content)
    
    print(f"Markdown report saved to: {markdown_path}")


def main():
    """Main execution function."""
    print("="*80)
    print("COMPREHENSIVE STOCK PREDICTION MODEL EXECUTION")
    print("="*80)
    print("This script will run both LSTM and NLP models for stock prediction.")
    print("Results will be combined into a comprehensive analysis report.")
    
    # Parse arguments
    args = parse_arguments()
    
    # Create base output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Define output directories
    lstm_output = os.path.join(args.output_dir, 'lstm_results')
    nlp_output = os.path.join(args.output_dir, 'nlp_results')
    
    success_count = 0
    total_models = 2
    
    # Execute LSTM model
    if not args.skip_lstm:
        lstm_command = [
            sys.executable, 'run_lstm_model.py',
            '--output_dir', lstm_output
        ]
        
        if args.quick:
            lstm_command.extend(['--epochs', '5', '--batch_size', '16'])
        
        if run_command(lstm_command, "LSTM Stock Price Prediction Model"):
            success_count += 1
    else:
        print("\\n⏭️ SKIPPING LSTM MODEL EXECUTION")
        total_models -= 1
    
    # Execute NLP model
    if not args.skip_nlp:
        nlp_command = [
            sys.executable, 'run_nlp_model.py',
            '--output_dir', nlp_output
        ]
        
        if args.quick:
            nlp_command.extend(['--test_split', '0.3'])
        
        if run_command(nlp_command, "NLP Sentiment Analysis Stock Prediction Model"):
            success_count += 1
    else:
        print("\\n⏭️ SKIPPING NLP MODEL EXECUTION")
        total_models -= 1
    
    # Create comprehensive summary
    lstm_results_path = os.path.join(lstm_output, 'results_summary.json')
    nlp_results_path = os.path.join(nlp_output, 'results_summary.json')
    
    create_summary_report(lstm_results_path, nlp_results_path, args.output_dir)
    
    # Final summary
    print("\\n" + "="*80)
    print("EXECUTION SUMMARY")
    print("="*80)
    print(f"Models executed successfully: {success_count}/{total_models}")
    
    if success_count == total_models:
        print("🎉 ALL MODELS EXECUTED SUCCESSFULLY!")
    elif success_count > 0:
        print("⚠️ PARTIAL SUCCESS - Some models failed")
    else:
        print("❌ ALL MODELS FAILED")
    
    print(f"\\n📁 Results Location: {args.output_dir}/")
    print("📊 Check the comprehensive_summary.json and execution_summary.md for detailed results")
    print("="*80)
    
    return success_count == total_models


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
