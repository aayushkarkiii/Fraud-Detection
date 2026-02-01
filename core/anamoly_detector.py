# core/anamoly_detector.py
"""
Fraud Detection using Isolation Forest
Detects potentially fraudulent transactions in transaction data
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler


def detect_frauds(df_features, contamination=0.05):
    """
    Detects fraudulent transactions using Isolation Forest.
    
    Args:
        df_features: DataFrame with fraud detection features from preprocess_features()
        contamination: Expected percentage of fraud (default 5%)
    
    Returns:
        DataFrame with original data + fraud detection columns:
        - anomaly_score: -1 = fraud, 1 = normal
        - fraud_probability: 0-1 scale (higher = more likely fraud)
        - risk_level: 'High', 'Medium', or 'Low'
    """
    # Create a copy
    df = df_features.copy()
    
    # Handle any infinite values
    df = df.replace([np.inf, -np.inf], 0)
    
    # Fill any remaining NaN values
    df = df.fillna(0)
    
    # Scale features for better performance
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df)
    
    # Initialize Isolation Forest
    model = IsolationForest(
        n_estimators=100,
        contamination=contamination,
        random_state=42,
        max_samples='auto',
        n_jobs=-1
    )
    
    # Fit and predict
    # Returns 1 for normal, -1 for anomalies (potential fraud)
    predictions = model.fit_predict(X_scaled)
    df['anomaly_score'] = predictions
    
    # Get anomaly scores (decision function)
    # Lower/more negative = more anomalous (likely fraud)
    decision_scores = model.decision_function(X_scaled)
    
    # Convert to probability-like score (0-1, higher = more fraud)
    # Invert: anomalies have low decision scores
    min_score = decision_scores.min()
    max_score = decision_scores.max()
    
    if max_score != min_score:
        # Normalize and invert
        fraud_prob = 1 - (decision_scores - min_score) / (max_score - min_score)
    else:
        fraud_prob = np.ones(len(decision_scores)) * 0.5
    
    df['fraud_probability'] = fraud_prob
    
    # Add risk levels
    df['risk_level'] = df['fraud_probability'].apply(
        lambda x: 'High' if x >= 0.7 else ('Medium' if x >= 0.4 else 'Low')
    )
    
    return df


def get_fraud_summary(df_with_scores):
    """
    Generate a summary of detected frauds.
    
    Args:
        df: DataFrame with anomaly scores and fraud probabilities
    
    Returns:
        dict with summary statistics
    """
    total = len(df_with_scores)
    frauds = df_with_scores[df_with_scores['anomaly_score'] == -1]
    fraud_count = len(frauds)
    
    high_risk = df_with_scores[df_with_scores['risk_level'] == 'High']
    medium_risk = df_with_scores[df_with_scores['risk_level'] == 'Medium']
    low_risk = df_with_scores[df_with_scores['risk_level'] == 'Low']
    
    return {
        'total_transactions': total,
        'fraud_count': fraud_count,
        'fraud_percentage': (fraud_count / total * 100) if total > 0 else 0,
        'high_risk_count': len(high_risk),
        'medium_risk_count': len(medium_risk),
        'low_risk_count': len(low_risk),
        'avg_fraud_probability': df_with_scores['fraud_probability'].mean(),
        'max_fraud_probability': df_with_scores['fraud_probability'].max()
    }


# Standalone usage for testing
if __name__ == "__main__":
    import sys
    from core.parser import parse_transaction_file
    from core.preprocessor import preprocess_features
    
    if len(sys.argv) < 2:
        print("Usage: python core/anamoly_detector.py <csv_file>")
        sys.exit(1)
    
    file_path = sys.argv[1]
    
    print("[🔁] Parsing transaction data...")
    df = parse_transaction_file(file_path)
    
    print("[⚙️] Extracting features...")
    df_features = preprocess_features(df)
    
    print("[🤖] Running fraud detection...")
    # Adjust contamination based on expected fraud rate
    df_results = detect_frauds(df_features, contamination=0.1)
    
    # Add original data back
    for col in df.columns:
        if not col.startswith('_'):
            df_results[col] = df[col].values
    
    print("\n[📊] Fraud Detection Summary:")
    summary = get_fraud_summary(df_results)
    for key, value in summary.items():
        if isinstance(value, float):
            print(f"  {key}: {value:.2f}")
        else:
            print(f"  {key}: {value}")
    
    print("\n[🚨] High Risk Transactions:")
    high_risk = df_results[df_results['risk_level'] == 'High']
    if not high_risk.empty:
        # Show key columns
        display_cols = ['fraud_probability', 'risk_level']
        # Add first few numeric columns
        for col in df.columns[:3]:
            display_cols.append(col)
        print(high_risk[display_cols].head(10))
    else:
        print("  No high-risk transactions found!")
    
    # Save results
    output_file = "detected_frauds.csv"
    df_results.to_csv(output_file, index=False)
    print(f"\n[💾] Full results saved to {output_file}")

