"""
SAP Generative AI Hub Chat Agent
Streamlit application for analyzing sales data with AI assistance
"""
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path
from datetime import datetime, timedelta
import os

# Add parent directory to path for imports
import sys
sys.path.insert(0, str(Path(__file__).parent))

from utils.data_loader import (
    load_sales_data, 
    get_column_info, 
    get_data_path
)
from agent.tools import (
    get_top_20_by_qty,
    get_top_20_by_value,
    get_top_20_by_qty_and_value,
    get_top_20_monthly,
    get_top_20_quarterly,
    get_top_20_by_period,
    get_data_summary, 
    build_data_context,
    search_items,
    find_column
)
from agent.sap_client import SalesDataAgent

# Page configuration
st.set_page_config(
    page_title="SAP Sales AI Agent",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for modern look
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: 700;
        background: linear-gradient(90deg, #0FAAFF 0%, #0050FF 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 1rem;
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1.5rem;
        border-radius: 15px;
        color: white;
        text-align: center;
    }
    .chat-message {
        padding: 1rem;
        border-radius: 10px;
        margin-bottom: 0.5rem;
    }
    .user-message {
        background-color: #e3f2fd;
        border-left: 4px solid #2196F3;
    }
    .assistant-message {
        background-color: #f5f5f5;
        border-left: 4px solid #4CAF50;
    }
    .analysis-card {
        background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
        padding: 1rem;
        border-radius: 10px;
        margin: 0.5rem 0;
        cursor: pointer;
    }
    .analysis-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 15px rgba(0,0,0,0.1);
    }
</style>
""", unsafe_allow_html=True)


def init_session_state():
    """Initialize session state variables."""
    if 'messages' not in st.session_state:
        st.session_state.messages = []
    if 'agent' not in st.session_state:
        st.session_state.agent = None
    if 'data_loaded' not in st.session_state:
        st.session_state.data_loaded = False
    if 'df' not in st.session_state:
        st.session_state.df = None
    if 'current_analysis' not in st.session_state:
        st.session_state.current_analysis = None


def load_data_section():
    """Handle data loading in the sidebar."""
    st.sidebar.header("📁 Data Source")
    
    # File uploader
    uploaded_file = st.sidebar.file_uploader(
        "Upload Sales Data CSV",
        type=['csv'],
        help="Upload your historic sales data CSV file"
    )
    
    # Or use existing file
    data_dir = get_data_path()
    existing_files = list(data_dir.glob("*.csv"))
    
    if existing_files:
        st.sidebar.markdown("**Or select existing file:**")
        selected_file = st.sidebar.selectbox(
            "Select file",
            options=[f.name for f in existing_files],
            label_visibility="collapsed"
        )
        use_existing = st.sidebar.button("📂 Load Selected File")
        
        if use_existing and selected_file:
            with st.spinner("Loading data..."):
                df, status = load_sales_data(str(data_dir / selected_file))
                if not df.empty:
                    st.session_state.df = df
                    st.session_state.data_loaded = True
                    st.sidebar.success(status)
                else:
                    st.sidebar.error(status)
    
    if uploaded_file is not None:
        with st.spinner("Loading uploaded data..."):
            df = pd.read_csv(uploaded_file, low_memory=False)
            df.columns = df.columns.str.strip()
            st.session_state.df = df
            st.session_state.data_loaded = True
            st.sidebar.success(f"✅ Loaded {len(df):,} records")
    
    # Display data info if loaded
    if st.session_state.data_loaded and st.session_state.df is not None:
        st.sidebar.markdown("---")
        st.sidebar.markdown("### 📊 Data Overview")
        
        df = st.session_state.df
        summary = get_data_summary(df)
        
        st.sidebar.metric("Total Records", f"{summary.get('total_records', 0):,}")
        
        if 'total_sales_value' in summary:
            st.sidebar.metric("Total Sales Value", f"{summary['total_sales_value']:,.2f}")
        
        if 'unique_stores' in summary:
            st.sidebar.metric("Unique Stores", summary['unique_stores'])
        
        # Initialize agent with data context and DataFrame
        if st.session_state.agent is None:
            context = build_data_context(df, summary)
            st.session_state.agent = SalesDataAgent(data_context=context, dataframe=df)
        else:
            # Update DataFrame if agent already exists
            st.session_state.agent.set_dataframe(df)


def display_top_20_analysis():
    """Display the Top 20 analysis section with all 6 options."""
    st.markdown("### 📈 Top 20 Items Analysis")
    
    if not st.session_state.data_loaded or st.session_state.df is None:
        st.warning("⚠️ Please load data first using the sidebar.")
        return
    
    df = st.session_state.df
    
    # Analysis selection
    st.markdown("**Select Analysis Type:**")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        if st.button("📦 1. Top 20 by Quantity", use_container_width=True):
            st.session_state.current_analysis = 'qty'
        if st.button("🔄 3. Top 20 by Qty & Value", use_container_width=True):
            st.session_state.current_analysis = 'combined'
        if st.button("📅 5. Quarterly Top 20", use_container_width=True):
            st.session_state.current_analysis = 'quarterly'
    
    with col2:
        if st.button("💰 2. Top 20 by Value", use_container_width=True):
            st.session_state.current_analysis = 'value'
        if st.button("📆 4. Monthly Top 20", use_container_width=True):
            st.session_state.current_analysis = 'monthly'
        if st.button("📊 6. Custom Period Top 20", use_container_width=True):
            st.session_state.current_analysis = 'period'
    
    st.markdown("---")
    
    # Show the selected analysis
    analysis = st.session_state.current_analysis
    
    if analysis == 'qty':
        top_20, title = get_top_20_by_qty(df)
        display_chart(top_20, title, 'Total Quantity')
    
    elif analysis == 'value':
        top_20, title = get_top_20_by_value(df)
        display_chart(top_20, title, 'Total Sales Value')
    
    elif analysis == 'combined':
        top_20, title = get_top_20_by_qty_and_value(df)
        if not top_20.empty:
            display_combined_chart(top_20, title)
    
    elif analysis == 'monthly':
        display_monthly_analysis(df)
    
    elif analysis == 'quarterly':
        display_quarterly_analysis(df)
    
    elif analysis == 'period':
        display_period_analysis(df)
    
    else:
        # Default view
        st.info("👆 Select an analysis type above to view Top 20 items")
        top_20, title = get_top_20_by_value(df)
        if not top_20.empty:
            display_chart(top_20, title, 'Total Sales Value')


def display_chart(data: pd.DataFrame, title: str, value_col: str):
    """Display a horizontal bar chart for Top 20."""
    if data.empty:
        st.error("No data available for this analysis")
        return
    
    st.subheader(title)
    
    fig = px.bar(
        data,
        x=value_col,
        y='Item',
        orientation='h',
        color=value_col,
        color_continuous_scale='Blues',
        title=title
    )
    
    fig.update_layout(
        yaxis={'categoryorder': 'total ascending'},
        height=600,
        showlegend=False,
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        xaxis_title=value_col,
        yaxis_title="Item"
    )
    
    st.plotly_chart(fig, use_container_width=True)
    
    # Data table
    with st.expander("📋 View Data Table"):
        st.dataframe(data, use_container_width=True)


def display_combined_chart(data: pd.DataFrame, title: str):
    """Display chart for combined Qty & Value analysis."""
    st.subheader(title)
    
    # Create a grouped bar chart
    fig = go.Figure()
    
    fig.add_trace(go.Bar(
        name='Quantity',
        y=data['Item'],
        x=data['Total Quantity'],
        orientation='h',
        marker_color='#2196F3'
    ))
    
    fig.add_trace(go.Bar(
        name='Value',
        y=data['Item'],
        x=data['Total Value'],
        orientation='h',
        marker_color='#4CAF50'
    ))
    
    fig.update_layout(
        barmode='group',
        height=700,
        title=title,
        yaxis={'categoryorder': 'total ascending'},
        plot_bgcolor='rgba(0,0,0,0)'
    )
    
    st.plotly_chart(fig, use_container_width=True)
    
    with st.expander("📋 View Data Table"):
        st.dataframe(data, use_container_width=True)


def display_monthly_analysis(df: pd.DataFrame):
    """Display monthly Top 20 analysis with month selector."""
    st.subheader("📆 Monthly Top 20 Analysis")
    
    date_col = find_column(df, 'posting_date')
    if not date_col:
        st.error("Date column not found in data")
        return
    
    df_copy = df.copy()
    df_copy[date_col] = pd.to_datetime(df_copy[date_col], errors='coerce')
    
    # Get available months
    df_copy['YearMonth'] = df_copy[date_col].dt.to_period('M')
    available_months = sorted(df_copy['YearMonth'].dropna().unique(), reverse=True)
    
    if not len(available_months):
        st.error("No valid dates found in data")
        return
    
    col1, col2 = st.columns([1, 3])
    with col1:
        selected_period = st.selectbox(
            "Select Month",
            options=[str(m) for m in available_months[:24]],  # Last 24 months
            index=0
        )
    
    if selected_period:
        year, month = map(int, selected_period.split('-'))
        top_20, title = get_top_20_monthly(df, year, month)
        display_chart(top_20, title, 'Monthly Sales Value')


def display_quarterly_analysis(df: pd.DataFrame):
    """Display quarterly Top 20 analysis with quarter selector."""
    st.subheader("📅 Quarterly Top 20 Analysis")
    
    date_col = find_column(df, 'posting_date')
    if not date_col:
        st.error("Date column not found in data")
        return
    
    df_copy = df.copy()
    df_copy[date_col] = pd.to_datetime(df_copy[date_col], errors='coerce')
    df_copy['Year'] = df_copy[date_col].dt.year
    df_copy['Quarter'] = df_copy[date_col].dt.quarter
    
    available_years = sorted(df_copy['Year'].dropna().unique(), reverse=True)
    
    col1, col2, col3 = st.columns([1, 1, 2])
    
    with col1:
        selected_year = st.selectbox("Year", options=available_years[:5])
    
    with col2:
        selected_quarter = st.selectbox("Quarter", options=[1, 2, 3, 4])
    
    if selected_year and selected_quarter:
        top_20, title = get_top_20_quarterly(df, int(selected_year), selected_quarter)
        display_chart(top_20, title, 'Quarterly Sales Value')


def display_period_analysis(df: pd.DataFrame):
    """Display custom period Top 20 analysis."""
    st.subheader("📊 Custom Period Top 20 Analysis")
    
    date_col = find_column(df, 'posting_date')
    if not date_col:
        st.error("Date column not found in data")
        return
    
    df_copy = df.copy()
    df_copy[date_col] = pd.to_datetime(df_copy[date_col], errors='coerce')
    
    min_date = df_copy[date_col].min().date()
    max_date = df_copy[date_col].max().date()
    
    col1, col2, col3 = st.columns([1, 1, 2])
    
    with col1:
        start_date = st.date_input("Start Date", value=min_date, min_value=min_date, max_value=max_date)
    
    with col2:
        end_date = st.date_input("End Date", value=max_date, min_value=min_date, max_value=max_date)
    
    if start_date and end_date:
        top_20, title = get_top_20_by_period(df, str(start_date), str(end_date))
        display_chart(top_20, title, 'Period Sales Value')


def chat_interface():
    """Display the chat interface."""
    st.markdown("### 💬 Ask the Sales AI Agent")
    
    if not st.session_state.data_loaded:
        st.info("📂 Load your sales data to start chatting with the AI agent.")
        return
    
    # Display chat history
    for message in st.session_state.messages:
        with st.chat_message(message['role']):
            st.write(message['content'])
    
    # Chat input
    user_input = st.chat_input("Ask about your sales data...")
    
    if user_input:
        # Add user message
        st.session_state.messages.append({
            'role': 'user',
            'content': user_input
        })
        
        # Get AI response
        with st.spinner("🤔 Thinking..."):
            try:
                if st.session_state.agent:
                    response = st.session_state.agent.chat(user_input)
                else:
                    response = "Agent not initialized. Please reload the page."
                
                st.session_state.messages.append({
                    'role': 'assistant',
                    'content': response
                })
            except Exception as e:
                error_msg = f"Error: {str(e)}"
                st.session_state.messages.append({
                    'role': 'assistant',
                    'content': error_msg
                })
        
        st.rerun()
    
    # Quick action buttons
    st.markdown("**💡 Quick Questions:**")
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        if st.button("📊 Data Summary"):
            st.session_state.messages.append({
                'role': 'user',
                'content': "Give me a summary of the sales data"
            })
            st.rerun()
    
    with col2:
        if st.button("🏆 Top Performers"):
            st.session_state.messages.append({
                'role': 'user',
                'content': "What are the top 20 performing items by sales value?"
            })
            st.rerun()
    
    with col3:
        if st.button("📈 Trends"):
            st.session_state.messages.append({
                'role': 'user',
                'content': "What sales trends do you see in the data?"
            })
            st.rerun()
    
    with col4:
        if st.button("🗑️ Clear"):
            st.session_state.messages = []
            if st.session_state.agent:
                st.session_state.agent.clear_history()
            st.rerun()


def data_explorer():
    """Display data explorer section."""
    st.markdown("### 🔍 Data Explorer")
    
    if not st.session_state.data_loaded or st.session_state.df is None:
        st.warning("⚠️ Please load data first.")
        return
    
    df = st.session_state.df
    
    tab1, tab2, tab3 = st.tabs(["📋 Preview", "📊 Columns", "🔎 Search"])
    
    with tab1:
        st.dataframe(df.head(100), use_container_width=True, height=400)
        st.caption(f"Showing first 100 of {len(df):,} records")
    
    with tab2:
        col_info = get_column_info(df)
        st.dataframe(col_info, use_container_width=True)
    
    with tab3:
        search_query = st.text_input("🔎 Search items:", placeholder="Enter product name...")
        if search_query:
            results = search_items(df, search_query)
            st.success(f"Found {len(results):,} matching records")
            st.dataframe(results.head(50), use_container_width=True)


def main():
    """Main application entry point."""
    init_session_state()
    
    # Header
    st.markdown('<p class="main-header">🤖 SAP Sales AI Agent</p>', unsafe_allow_html=True)
    st.markdown("*Powered by SAP Generative AI Hub (GPT-5) & Streamlit*")
    
    # Sidebar for data loading
    load_data_section()
    
    # Main content tabs
    tab1, tab2, tab3 = st.tabs(["📈 Top 20 Analysis", "💬 AI Chat", "🔍 Data Explorer"])
    
    with tab1:
        display_top_20_analysis()
    
    with tab2:
        chat_interface()
    
    with tab3:
        data_explorer()
    
    # Footer
    st.markdown("---")
    st.markdown(
        "<center><small>Built with ❤️ using SAP Generative AI Hub & Streamlit | © 2026</small></center>",
        unsafe_allow_html=True
    )


if __name__ == "__main__":
    main()
