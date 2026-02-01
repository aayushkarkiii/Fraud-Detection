# core/preprocessor.py
"""
Fraud Detection Feature Engineering
Extracts fraud-specific features from transaction data
"""

import pandas as pd
import numpy as np
import re
from datetime import datetime
from collections import Counter


def preprocess_features(df, column_info=None):
    """
    Extract fraud detection features from transaction data.
    
    Args:
        df: DataFrame with transaction data
        column_info: Dict from detect_column_types() (auto-detected if None)
    
    Returns:
        DataFrame with engineered features for fraud detection
    """
    df = df.copy()
    
    # Auto-detect column types if not provided
    if column_info is None:
        column_info = detect_column_types_fraud(df)
    
    # Extract column names
    amount_col = column_info.get('amount', [])
    user_col = column_info.get('user_id', [])
    merchant_col = column_info.get('merchant', [])
    location_col = column_info.get('location', [])
    datetime_col = column_info.get('datetime', [])
    numeric_cols = column_info.get('numeric', [])
    
    # Use first available column for each type
    amount_col = amount_col[0] if amount_col else None
    user_col = user_col[0] if user_col else None
    merchant_col = merchant_col[0] if merchant_col else None
    location_col = location_col[0] if location_col else None
    datetime_col = datetime_col[0] if datetime_col else None
    
    # ======================================
    # FEATURE ENGINEERING
    # ======================================
    
    features = pd.DataFrame(index=df.index)
    
    # 1. Transaction Amount Features
    if amount_col and amount_col in df.columns:
        amounts = pd.to_numeric(df[amount_col], errors='coerce').fillna(0)
        
        features['amount'] = amounts
        features['log_amount'] = np.log1p(np.abs(amounts))  # Log-transformed amount
        
        # Z-score (how unusual is this amount)
        mean_amt = amounts.mean()
        std_amt = amounts.std()
        if std_amt > 0:
            features['amount_zscore'] = (amounts - mean_amt) / std_amt
        else:
            features['amount_zscore'] = 0
        
        # Amount percentile
        features['amount_percentile'] = amounts.rank(pct=True)
        
        # High amount flag
        features['is_high_amount'] = (amounts > amounts.quantile(0.95)).astype(int)
        
        # Very high amount (top 1%)
        features['is_very_high_amount'] = (amounts > amounts.quantile(0.99)).astype(int)
        
        # Round amount detection (often suspicious)
        features['is_round_amount'] = amounts.apply(lambda x: 1 if x > 0 and x == round(x, -2) else 0)
        
        # Unusual hour detection (2 AM - 5 AM is higher risk)
        if datetime_col and datetime_col in df.columns:
            features['is_unusual_hour'] = extract_hour(df[datetime_col]).apply(
                lambda h: 1 if h and h >= 2 and h <= 5 else 0
            )
    else:
        # Fallback: use first numeric column as amount
        if numeric_cols:
            amounts = pd.to_numeric(df[numeric_cols[0]], errors='coerce').fillna(0)
            features['amount'] = amounts
            features['log_amount'] = np.log1p(np.abs(amounts))
            mean_amt = amounts.mean()
            std_amt = amounts.std()
            if std_amt > 0:
                features['amount_zscore'] = (amounts - mean_amt) / std_amt
            else:
                features['amount_zscore'] = 0
            features['amount_percentile'] = amounts.rank(pct=True)
            features['is_high_amount'] = 0
            features['is_very_high_amount'] = 0
            features['is_round_amount'] = 0
        else:
            features['amount'] = 0
            features['log_amount'] = 0
            features['amount_zscore'] = 0
            features['amount_percentile'] = 0.5
            features['is_high_amount'] = 0
            features['is_very_high_amount'] = 0
            features['is_round_amount'] = 0
    
    # 2. Transaction Velocity Features
    if user_col and user_col in df.columns:
        # Count transactions per user
        user_counts = df.groupby(user_col).cumcount()
        features['user_transaction_count'] = user_counts
        
        # Transaction frequency (how many transactions user has done before)
        user_transaction_counts = df[user_col].map(Counter(df[user_col]))
        features['user_total_transactions'] = user_transaction_counts.values
        
        # First transaction flag
        features['is_first_transaction'] = (features['user_total_transactions'] == 1).astype(int)
        
        # High velocity flag (many transactions in short time)
        features['is_high_velocity'] = (user_transaction_counts.values > 10).astype(int)
    else:
        features['user_transaction_count'] = 0
        features['user_total_transactions'] = 1
        features['is_first_transaction'] = 1
        features['is_high_velocity'] = 0
    
    # 3. Merchant/Risk Features
    if merchant_col and merchant_col in df.columns:
        # High-risk merchant categories
        high_risk_categories = ['gambling', 'crypto', 'adult', 'wire_transfer', 'money_order']
        features['is_high_risk_merchant'] = df[merchant_col].apply(
            lambda x: 1 if any(r in str(x).lower() for r in high_risk_categories) else 0
        )
        
        # Merchant code (encoded)
        merchant_mapping = {m: i for i, m in enumerate(df[merchant_col].unique())}
        features['merchant_code'] = df[merchant_col].map(merchant_mapping).fillna(-1)
    else:
        features['is_high_risk_merchant'] = 0
        features['merchant_code'] = 0
    
    # 4. Location Features
    if location_col and location_col in df.columns:
        # Foreign transaction (non-domestic)
        # For simplicity, check if location contains common foreign indicators
        foreign_indicators = ['uk', 'europe', 'asia', 'africa', 'australia', 'canada', 'mexico']
        features['is_foreign'] = df[location_col].apply(
            lambda x: 1 if any(ind in str(x).lower() for ind in foreign_indicators) else 0
        )
    else:
        features['is_foreign'] = 0
    
    # 5. Time-based Features
    if datetime_col and datetime_col in df.columns:
        hour = extract_hour(df[datetime_col])
        features['hour'] = hour.fillna(12)  # Default to noon if parsing fails
        
        # Off-hours (night time)
        features['is_night_time'] = hour.apply(lambda h: 1 if h and (h < 6 or h > 22) else 0)
        
        # Weekend
        day_of_week = extract_day_of_week(df[datetime_col])
        features['is_weekend'] = day_of_week.apply(lambda d: 1 if d in [5, 6] else 0)
    else:
        features['hour'] = 12
        features['is_night_time'] = 0
        features['is_weekend'] = 0
    
    # 6. Transaction Pattern Features
    def check_special_chars(row):
        for col in row.index:
            val = row[col]
            if isinstance(val, str) and re.search(r'[!@#$%^&*(){}]', val):
                return 1
        return 0
    
    features['has_special_chars'] = df.apply(check_special_chars, axis=1)
    
    # 7. Missing Value Indicators (missing data can be suspicious)
    features['has_missing_values'] = df.isnull().any(axis=1).astype(int)
    
    # 8. Categorical Feature Encoding (for categorical columns)
    for cat_col in column_info.get('categorical', []):
        if cat_col in df.columns and cat_col not in [merchant_col, location_col]:
            # One-hot encode with limit to prevent explosion
            top_cats = df[cat_col].value_counts().head(10).index
            for cat in top_cats:
                features[f'{cat_col}_{cat}'] = (df[cat_col] == cat).astype(int)
    
    # Fill any NaN values
    features = features.fillna(0)
    
    return features


def detect_column_types_fraud(df):
    """
    Auto-detect column types for fraud detection features.
    Enhanced version specifically for transaction data.
    """
    column_info = {
        'numeric': [],
        'categorical': [],
        'datetime': [],
        'amount': [],
        'location': [],
        'user_id': [],
        'merchant': []
    }
    
    # Keywords for column identification
    amount_keywords = ['amount', 'price', 'cost', 'value', 'sum', 'total', 'debit', 'credit', 'transaction']
    location_keywords = ['location', 'city', 'country', 'state', 'region', 'address', 'nation']
    user_keywords = ['user', 'customer', 'account', 'id', 'user_id', 'customer_id', 'cardholder']
    merchant_keywords = ['merchant', 'vendor', 'store', 'merchant_name', 'merchant_category', 'category']
    datetime_keywords = ['date', 'time', 'timestamp', 'datetime', 'created_at', 'transaction_date']
    
    for col in df.columns:
        if col.startswith('_'):
            continue
            
        col_lower = col.lower().replace('_', '').replace(' ', '')
        
        # Check for amount columns
        if any(kw in col_lower for kw in amount_keywords):
            column_info['amount'].append(col)
            column_info['numeric'].append(col)
            continue
        
        # Check for location columns
        if any(kw in col_lower for kw in location_keywords):
            column_info['location'].append(col)
            continue
        
        # Check for user ID columns
        if any(kw in col_lower for kw in user_keywords) and ('id' in col_lower or 'no' in col_lower):
            column_info['user_id'].append(col)
            continue
        
        # Check for merchant columns
        if any(kw in col_lower for kw in merchant_keywords):
            column_info['merchant'].append(col)
            column_info['categorical'].append(col)
            continue
        
        # Check for datetime columns
        if any(kw in col_lower for kw in datetime_keywords):
            column_info['datetime'].append(col)
            continue
        
        # Determine type based on data
        try:
            if pd.api.types.is_numeric_dtype(df[col]):
                column_info['numeric'].append(col)
            elif pd.api.types.is_string_dtype(df[col]):
                unique_ratio = df[col].nunique() / len(df) if len(df) > 0 else 1
                if unique_ratio < 0.3:  # Low cardinality = categorical
                    column_info['categorical'].append(col)
                elif unique_ratio >= 0.9:  # High cardinality = likely identifier
                    pass  # Skip identifiers
                else:
                    column_info['numeric'].append(col)
        except:
            pass
    
    return column_info


def extract_hour(datetime_series):
    """Extract hour from datetime values."""
    hours = []
    for val in datetime_series:
        try:
            if pd.isna(val):
                hours.append(None)
                continue
            val_str = str(val)
            # Try parsing as datetime
            dt = pd.to_datetime(val_str, errors='coerce')
            if pd.notna(dt):
                hours.append(dt.hour)
            else:
                # Try extracting from string (e.g., "14:30")
                match = re.search(r'(\d{1,2}):(\d{2})', str(val))
                if match:
                    hours.append(int(match.group(1)))
                else:
                    hours.append(None)
        except:
            hours.append(None)
    return pd.Series(hours)


def extract_day_of_week(datetime_series):
    """Extract day of week from datetime values."""
    days = []
    for val in datetime_series:
        try:
            if pd.isna(val):
                days.append(None)
                continue
            dt = pd.to_datetime(str(val), errors='coerce')
            if pd.notna(dt):
                days.append(dt.dayofweek)
            else:
                days.append(None)
        except:
            days.append(None)
    return pd.Series(days)


# Standalone usage for testing
if __name__ == "__main__":
    import sys
    from core.parser import parse_transaction_file
    
    if len(sys.argv) < 2:
        print("Usage: python core/preprocessor.py <csv_file>")
        sys.exit(1)
    
    file_path = sys.argv[1]
    print(f"[📂] Loading: {file_path}")
    
    df = parse_transaction_file(file_path)
    print(f"[✅] Loaded {len(df)} transactions")
    
    print("\n[⚙️] Extracting features...")
    features = preprocess_features(df)
    print(f"[✅] Generated {len(features.columns)} features:")
    print(features.columns.tolist())
    print(f"\n[📊] Feature preview:")
    print(features.head())

