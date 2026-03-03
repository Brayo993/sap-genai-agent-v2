"""
Agent Tools for Sales Data Analysis
Provides functions for querying and analyzing sales data with specific Top 20 logics
"""
import pandas as pd
from typing import Dict, List, Any, Optional, Tuple
from datetime import datetime


# Column mapping based on the data structure
COLUMN_MAP = {
    'store': 'Store',
    'posting_date': 'Posting Date',
    'pos_number': 'POS Number',
    'transaction_number': 'Transaction Number',
    'quantity': 'Quantity in Sales Unit',
    'sales_unit': 'Sales Unit',
    'sales_value': 'Actual Retail Value',
    'material_number': 'Material Number',
    'material_description': 'Material Description',
    'material_group': 'Material Group',
    'material_group_desc': 'Material Group Description',
    'current_stock': 'Current Stock'
}


def find_column(df: pd.DataFrame, key: str) -> Optional[str]:
    """Find the actual column name in the DataFrame that matches a key."""
    expected = COLUMN_MAP.get(key, key)
    
    # Exact match
    if expected in df.columns:
        return expected
    
    # Case-insensitive match
    for col in df.columns:
        if col.lower().strip() == expected.lower().strip():
            return col
    
    # Partial match
    for col in df.columns:
        if expected.lower() in col.lower():
            return col
    
    return None


def get_top_20_by_qty(df: pd.DataFrame) -> Tuple[pd.DataFrame, str]:
    """
    Logic 1: Top 20 Items based on Quantity
    """
    qty_col = find_column(df, 'quantity')
    item_col = find_column(df, 'material_description')
    item_code_col = find_column(df, 'material_number')
    
    if not qty_col or not item_col:
        return pd.DataFrame(), f"Required columns not found. Need: quantity and material columns"
    
    # Group by item and sum quantity
    grouped = df.groupby([item_col])[qty_col].sum().reset_index()
    grouped.columns = ['Item', 'Total Quantity']
    top_20 = grouped.nlargest(20, 'Total Quantity')
    
    return top_20, "Top 20 Items by Quantity Sold"


def get_top_20_by_value(df: pd.DataFrame) -> Tuple[pd.DataFrame, str]:
    """
    Logic 2: Top 20 Items based on Value
    """
    value_col = find_column(df, 'sales_value')
    item_col = find_column(df, 'material_description')
    
    if not value_col or not item_col:
        return pd.DataFrame(), f"Required columns not found"
    
    # Group by item and sum value
    grouped = df.groupby([item_col])[value_col].sum().reset_index()
    grouped.columns = ['Item', 'Total Sales Value']
    top_20 = grouped.nlargest(20, 'Total Sales Value')
    
    return top_20, "Top 20 Items by Sales Value"


def get_top_20_by_qty_and_value(df: pd.DataFrame) -> Tuple[pd.DataFrame, str]:
    """
    Logic 3: Top 20 Items based on Qty & Value (combined ranking)
    """
    qty_col = find_column(df, 'quantity')
    value_col = find_column(df, 'sales_value')
    item_col = find_column(df, 'material_description')
    
    if not qty_col or not value_col or not item_col:
        return pd.DataFrame(), f"Required columns not found"
    
    # Group by item
    grouped = df.groupby([item_col]).agg({
        qty_col: 'sum',
        value_col: 'sum'
    }).reset_index()
    grouped.columns = ['Item', 'Total Quantity', 'Total Value']
    
    # Normalize and create combined score
    grouped['Qty_Rank'] = grouped['Total Quantity'].rank(pct=True)
    grouped['Value_Rank'] = grouped['Total Value'].rank(pct=True)
    grouped['Combined_Score'] = (grouped['Qty_Rank'] + grouped['Value_Rank']) / 2
    
    top_20 = grouped.nlargest(20, 'Combined_Score')[['Item', 'Total Quantity', 'Total Value', 'Combined_Score']]
    
    return top_20, "Top 20 Items by Combined Quantity & Value"


def get_top_20_monthly(df: pd.DataFrame, year: int = None, month: int = None) -> Tuple[pd.DataFrame, str]:
    """
    Logic 4: Month Wise Top 20 Items Based on Value
    """
    date_col = find_column(df, 'posting_date')
    value_col = find_column(df, 'sales_value')
    item_col = find_column(df, 'material_description')
    
    if not date_col or not value_col or not item_col:
        return pd.DataFrame(), f"Required columns not found"
    
    # Convert to datetime
    df_copy = df.copy()
    df_copy[date_col] = pd.to_datetime(df_copy[date_col], errors='coerce')
    
    # Extract year and month
    df_copy['Year'] = df_copy[date_col].dt.year
    df_copy['Month'] = df_copy[date_col].dt.month
    
    # Filter by specific month if provided, otherwise use latest
    if year and month:
        df_filtered = df_copy[(df_copy['Year'] == year) & (df_copy['Month'] == month)]
        period_label = f"{year}-{month:02d}"
    else:
        # Use the latest month in data
        latest = df_copy[date_col].max()
        df_filtered = df_copy[(df_copy['Year'] == latest.year) & (df_copy['Month'] == latest.month)]
        period_label = f"{latest.year}-{latest.month:02d}"
    
    # Group and get top 20
    grouped = df_filtered.groupby([item_col])[value_col].sum().reset_index()
    grouped.columns = ['Item', 'Monthly Sales Value']
    top_20 = grouped.nlargest(20, 'Monthly Sales Value')
    
    return top_20, f"Top 20 Items for {period_label}"


def get_top_20_quarterly(df: pd.DataFrame, year: int = None, quarter: int = None) -> Tuple[pd.DataFrame, str]:
    """
    Logic 5: Quarter Wise Top 20 Items Based on Value
    """
    date_col = find_column(df, 'posting_date')
    value_col = find_column(df, 'sales_value')
    item_col = find_column(df, 'material_description')
    
    if not date_col or not value_col or not item_col:
        return pd.DataFrame(), f"Required columns not found"
    
    df_copy = df.copy()
    df_copy[date_col] = pd.to_datetime(df_copy[date_col], errors='coerce')
    df_copy['Year'] = df_copy[date_col].dt.year
    df_copy['Quarter'] = df_copy[date_col].dt.quarter
    
    if year and quarter:
        df_filtered = df_copy[(df_copy['Year'] == year) & (df_copy['Quarter'] == quarter)]
        period_label = f"Q{quarter} {year}"
    else:
        latest = df_copy[date_col].max()
        df_filtered = df_copy[(df_copy['Year'] == latest.year) & (df_copy['Quarter'] == latest.quarter)]
        period_label = f"Q{latest.quarter} {latest.year}"
    
    grouped = df_filtered.groupby([item_col])[value_col].sum().reset_index()
    grouped.columns = ['Item', 'Quarterly Sales Value']
    top_20 = grouped.nlargest(20, 'Quarterly Sales Value')
    
    return top_20, f"Top 20 Items for {period_label}"


def get_top_20_by_period(df: pd.DataFrame, start_date: str, end_date: str) -> Tuple[pd.DataFrame, str]:
    """
    Logic 6: Based Period Top 20 Items Based on Value
    """
    date_col = find_column(df, 'posting_date')
    value_col = find_column(df, 'sales_value')
    item_col = find_column(df, 'material_description')
    
    if not date_col or not value_col or not item_col:
        return pd.DataFrame(), f"Required columns not found"
    
    df_copy = df.copy()
    df_copy[date_col] = pd.to_datetime(df_copy[date_col], errors='coerce')
    
    # Filter by date range
    start = pd.to_datetime(start_date)
    end = pd.to_datetime(end_date)
    df_filtered = df_copy[(df_copy[date_col] >= start) & (df_copy[date_col] <= end)]
    
    grouped = df_filtered.groupby([item_col])[value_col].sum().reset_index()
    grouped.columns = ['Item', 'Period Sales Value']
    top_20 = grouped.nlargest(20, 'Period Sales Value')
    
    return top_20, f"Top 20 Items from {start_date} to {end_date}"


def get_data_summary(df: pd.DataFrame) -> Dict[str, Any]:
    """Generate a summary of the sales data."""
    if df.empty:
        return {"error": "DataFrame is empty"}
    
    date_col = find_column(df, 'posting_date')
    value_col = find_column(df, 'sales_value')
    qty_col = find_column(df, 'quantity')
    store_col = find_column(df, 'store')
    
    summary = {
        "total_records": len(df),
        "columns": list(df.columns),
    }
    
    if value_col and value_col in df.columns:
        summary["total_sales_value"] = float(df[value_col].sum())
    
    if qty_col and qty_col in df.columns:
        summary["total_quantity"] = float(df[qty_col].sum())
    
    if store_col and store_col in df.columns:
        summary["unique_stores"] = int(df[store_col].nunique())
    
    if date_col and date_col in df.columns:
        df[date_col] = pd.to_datetime(df[date_col], errors='coerce')
        summary["date_range"] = {
            "min": str(df[date_col].min()),
            "max": str(df[date_col].max())
        }
    
    return summary


def build_data_context(df: pd.DataFrame, summary: Dict = None) -> str:
    """Build a context string for the AI agent with EXACT pre-computed values."""
    if summary is None:
        summary = get_data_summary(df)
    
    # Pre-compute EXACT monthly totals to prevent hallucination
    monthly_totals = ""
    date_col = find_column(df, 'posting_date')
    value_col = find_column(df, 'actual_retail_value')
    
    if date_col and value_col:
        df_copy = df.copy()
        df_copy[date_col] = pd.to_datetime(df_copy[date_col], errors='coerce')
        df_copy = df_copy.dropna(subset=[date_col])
        df_copy['Month'] = df_copy[date_col].dt.to_period('M').astype(str)
        
        monthly = df_copy.groupby('Month')[value_col].sum().reset_index()
        monthly.columns = ['Month', 'Total']
        monthly = monthly.sort_values('Month')
        
        monthly_totals = "\n\nEXACT MONTHLY TOTAL ACTUAL RETAIL VALUE (VERIFIED FROM SOURCE DATA):\n"
        monthly_totals += "| Month | Total Actual Retail Value |\n"
        monthly_totals += "|-------|---------------------------|\n"
        for _, row in monthly.iterrows():
            monthly_totals += f"| {row['Month']} | {row['Total']:,.2f} |\n"
        monthly_totals += f"\n**GRAND TOTAL: {monthly['Total'].sum():,.2f}**\n"
        monthly_totals += "\nIMPORTANT: Always use these EXACT values when answering questions about monthly sales. Do NOT compute or estimate - use these verified totals.\n"
    
    context = f"""
SALES DATA OVERVIEW:
- Total Records: {summary.get('total_records', 0):,}
- Total Sales Value: {summary.get('total_sales_value', 0):,.2f}
- Total Quantity Sold: {summary.get('total_quantity', 0):,.0f}
- Unique Stores: {summary.get('unique_stores', 'N/A')}
- Date Range: {summary.get('date_range', {}).get('min', 'N/A')} to {summary.get('date_range', {}).get('max', 'N/A')}
{monthly_totals}
AVAILABLE COLUMNS:
{', '.join(summary.get('columns', []))}

TOP 20 ANALYSIS OPTIONS:
1. Top 20 by Quantity - Items with highest sales volume
2. Top 20 by Value - Items with highest sales revenue
3. Top 20 by Qty & Value - Combined ranking
4. Monthly Top 20 - Best sellers by month
5. Quarterly Top 20 - Best sellers by quarter
6. Period Top 20 - Best sellers for custom date range

SAMPLE DATA (first 3 rows):
{df.head(3).to_string()}
"""
    return context


def search_items(df: pd.DataFrame, search_term: str) -> pd.DataFrame:
    """Search for items in the data."""
    if df.empty:
        return df
    
    item_col = find_column(df, 'material_description')
    if item_col:
        mask = df[item_col].astype(str).str.lower().str.contains(search_term.lower(), na=False)
        return df[mask]
    
    return df
