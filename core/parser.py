# core/parser.py
"""
Transaction Parser for Fraud Detection System
Supports CSV files with transaction data
"""

import os
import pandas as pd
import re


def parse_transaction_file(file_path):
    """
    Reads a CSV or TXT file containing transaction data and returns a DataFrame.
    
    Supports various formats:
    - CSV with headers
    - Tab-separated files
    - Transaction logs with common columns
    
    Args:
        file_path: Path to the transaction data file
    
    Returns:
        pd.DataFrame: DataFrame with transaction data
    
    Raises:
        FileNotFoundError: If file doesn't exist
        ValueError: If file format is unsupported
    """
    if not os.path.isfile(file_path):
        raise FileNotFoundError(f"File not found: {file_path}")
    
    file_ext = os.path.splitext(file_path)[-1].lower()
    
    # Support CSV and TXT files
    if file_ext not in ['.csv', '.txt']:
        raise ValueError("Only .csv or .txt files are supported for fraud detection.")
    
    try:
        # Try to read as CSV first
        if file_ext == '.csv':
            df = pd.read_csv(file_path)
        else:
            # Try tab-separated, then comma-separated
            try:
                df = pd.read_csv(file_path, sep='\t')
            except:
                df = pd.read_csv(file_path)
        
        # Clean column names (strip whitespace)
        df.columns = df.columns.str.strip()
        
        # Remove empty rows
        df = df.dropna(how='all')
        
        # Store original columns as a DataFrame attribute (not a column)
        df._original_columns = df.columns.tolist()
        
        return df
        
    except Exception as e:
        raise ValueError(f"Error parsing file: {str(e)}")


def detect_column_types(df):
    """
    Auto-detect column types for fraud detection features.
    
    Returns dict with column names categorized by type:
    - numeric: Columns with numerical values
    - categorical: Columns with categorical values
    - datetime: Columns that could be dates/times
    - amount: Columns likely containing transaction amounts
    - location: Columns likely containing location data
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
    amount_keywords = ['amount', 'price', 'cost', 'value', 'sum', 'total', 'debit', 'credit']
    location_keywords = ['location', 'city', 'country', 'state', 'region', 'address']
    user_keywords = ['user', 'customer', 'account', 'id', 'user_id', 'customer_id']
    merchant_keywords = ['merchant', 'vendor', 'store', 'merchant_name', 'merchant_category']
    datetime_keywords = ['date', 'time', 'timestamp', 'datetime', 'created_at']
    
    for col in df.columns:
        if col.startswith('_'):
            continue
            
        col_lower = col.lower()
        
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
        if any(kw in col_lower for kw in user_keywords) and 'id' in col_lower:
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
        if df[col].dtype in ['int64', 'float64']:
            column_info['numeric'].append(col)
        elif df[col].dtype == 'object':
            # Check if categorical (few unique values)
            unique_ratio = df[col].nunique() / len(df)
            if unique_ratio < 0.5:  # Less than 50% unique values
                column_info['categorical'].append(col)
            else:
                column_info['numeric'].append(col)
    
    return column_info


# Standalone usage for testing
if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("Usage: python core/parser.py <csv_file>")
        sys.exit(1)
    
    file_path = sys.argv[1]
    print(f"[📂] Parsing: {file_path}")
    
    df = parse_transaction_file(file_path)
    print(f"[✅] Loaded {len(df)} transactions")
    print(f"[📊] Columns: {list(df.columns)}")
    
    col_info = detect_column_types(df)
    print(f"[🏷️] Detected column types:")
    for key, cols in col_info.items():
        if cols:
            print(f"    {key}: {cols}")

