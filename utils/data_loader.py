"""
Data Loader Utilities
Handles CSV loading, caching, and preprocessing for the sales data
"""
import pandas as pd
import streamlit as st
from pathlib import Path
from typing import Optional, Tuple
import os
import re


def get_data_path() -> Path:
    """Get the path to the data directory."""
    current_dir = Path(__file__).parent.parent
    data_dir = current_dir / "data"
    data_dir.mkdir(exist_ok=True)
    return data_dir


def clean_numeric_column(series: pd.Series) -> pd.Series:
    """
    Clean a column that might have European number format.
    Handles cases like '1.002.505' (European) -> 1002505
    """
    if series.dtype == 'object':
        # Check if it looks like European format (multiple periods)
        sample = series.dropna().head(100).astype(str)
        
        # Count values with multiple periods (European thousand separators)
        multiple_periods = sample.str.count(r'\.').gt(1).sum()
        
        if multiple_periods > len(sample) * 0.3:  # More than 30% have multiple periods
            # European format: remove periods (thousand sep), replace comma with period (decimal)
            cleaned = series.astype(str).str.replace('.', '', regex=False)
            cleaned = cleaned.str.replace(',', '.', regex=False)
            return pd.to_numeric(cleaned, errors='coerce')
        else:
            # Try standard conversion
            return pd.to_numeric(series, errors='coerce')
    
    return series


def auto_convert_numeric_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Automatically detect and convert numeric columns.
    Handles European number format (periods as thousand separators).
    """
    df_copy = df.copy()
    
    # Columns likely to be numeric based on names
    numeric_keywords = ['quantity', 'qty', 'value', 'amount', 'price', 'cost', 
                        'stock', 'retail', 'sales', 'total', 'number', 'count']
    
    for col in df_copy.columns:
        # Skip if already numeric
        if df_copy[col].dtype in ['int64', 'float64', 'int32', 'float32']:
            continue
        
        # Check if column name suggests it should be numeric
        col_lower = col.lower()
        should_be_numeric = any(kw in col_lower for kw in numeric_keywords)
        
        if should_be_numeric or df_copy[col].dtype == 'object':
            # Try to convert
            try:
                converted = clean_numeric_column(df_copy[col])
                # Only use conversion if most values are valid
                if converted.notna().sum() > len(converted) * 0.5:
                    # Check if it looks like a reasonable numeric column
                    if should_be_numeric:
                        df_copy[col] = converted
            except Exception:
                pass
    
    return df_copy


@st.cache_data(ttl=3600)  # Cache for 1 hour
def load_sales_data(file_path: Optional[str] = None, 
                    nrows: Optional[int] = None) -> Tuple[pd.DataFrame, str]:
    """
    Load the sales data from CSV file.
    Uses Streamlit caching for performance.
    
    Args:
        file_path: Path to CSV file. If None, looks in data directory
        nrows: Number of rows to load (useful for large files)
    
    Returns:
        Tuple of (DataFrame, status message)
    """
    try:
        if file_path is None:
            # Look for CSV in data directory
            data_dir = get_data_path()
            csv_files = list(data_dir.glob("*.csv"))
            
            if not csv_files:
                return pd.DataFrame(), "No CSV files found in data directory"
            
            file_path = str(csv_files[0])
        
        # Load CSV with different encodings to handle special characters
        encodings = ['utf-8', 'latin-1', 'cp1252']
        df = None
        
        for encoding in encodings:
            try:
                if nrows:
                    df = pd.read_csv(file_path, nrows=nrows, low_memory=False, encoding=encoding)
                else:
                    df = pd.read_csv(file_path, low_memory=False, encoding=encoding)
                break
            except UnicodeDecodeError:
                continue
        
        if df is None:
            return pd.DataFrame(), "Could not read file with any encoding"
        
        # Clean column names (remove extra spaces)
        df.columns = df.columns.str.strip()
        
        # Auto-convert numeric columns (handles European format)
        df = auto_convert_numeric_columns(df)
        
        return df, f"Successfully loaded {len(df):,} records from {Path(file_path).name}"
    
    except Exception as e:
        return pd.DataFrame(), f"Error loading data: {str(e)}"


def get_column_info(df: pd.DataFrame) -> pd.DataFrame:
    """
    Get information about DataFrame columns.
    
    Args:
        df: The DataFrame to analyze
    
    Returns:
        DataFrame with column information
    """
    info = []
    for col in df.columns:
        col_info = {
            "Column": col,
            "Type": str(df[col].dtype),
            "Non-Null Count": df[col].count(),
            "Null Count": df[col].isnull().sum(),
            "Unique Values": df[col].nunique()
        }
        
        # Add sample values
        sample_vals = df[col].dropna().head(3).tolist()
        col_info["Sample Values"] = str(sample_vals)[:50]
        
        info.append(col_info)
    
    return pd.DataFrame(info)


def detect_date_columns(df: pd.DataFrame) -> list:
    """
    Detect columns that likely contain dates.
    
    Args:
        df: The DataFrame to analyze
    
    Returns:
        List of column names that appear to be dates
    """
    date_columns = []
    
    date_keywords = ['date', 'time', 'created', 'updated', 'timestamp', 
                     'day', 'month', 'year', 'period', 'posting']
    
    for col in df.columns:
        # Check column name
        if any(keyword in col.lower() for keyword in date_keywords):
            date_columns.append(col)
            continue
        
        # Try to parse as date (check first non-null value)
        if df[col].dtype == 'object':
            sample = df[col].dropna().iloc[0] if len(df[col].dropna()) > 0 else None
            if sample:
                try:
                    pd.to_datetime(sample)
                    date_columns.append(col)
                except:
                    pass
    
    return date_columns


def detect_numeric_columns(df: pd.DataFrame) -> list:
    """
    Detect numeric columns suitable for aggregation.
    
    Args:
        df: The DataFrame to analyze
    
    Returns:
        List of numeric column names
    """
    return df.select_dtypes(include=['int64', 'float64', 'int32', 'float32']).columns.tolist()


def detect_category_columns(df: pd.DataFrame, max_unique: int = 100) -> list:
    """
    Detect columns suitable for grouping/categorization.
    
    Args:
        df: The DataFrame to analyze
        max_unique: Maximum unique values for a column to be considered categorical
    
    Returns:
        List of categorical column names
    """
    category_cols = []
    
    for col in df.columns:
        unique_count = df[col].nunique()
        if 1 < unique_count <= max_unique:
            category_cols.append(col)
    
    return category_cols
