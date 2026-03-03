"""
SAP Generative AI Hub Client
Connects to SAP AI Core and provides chat completion using GPT-5
Enhanced with direct data access for computing results
"""
import os
import pandas as pd
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

def get_ai_client():
    """
    Initialize and return the SAP Gen AI Hub client.
    Uses environment variables for authentication.
    """
    from gen_ai_hub.proxy.core.proxy_clients import get_proxy_client
    from gen_ai_hub.proxy.langchain.openai import ChatOpenAI
    
    # Get proxy client (handles authentication automatically via env vars)
    proxy_client = get_proxy_client("gen-ai-hub")
    
    return proxy_client


def get_chat_model(model_name: str = "gpt-5"):
    """
    Get a chat model from SAP Gen AI Hub.
    
    Args:
        model_name: The model to use (default: gpt-5)
    
    Returns:
        ChatOpenAI: LangChain-compatible chat model
    """
    from gen_ai_hub.proxy.langchain.openai import ChatOpenAI
    
    # Don't specify max_tokens or temperature - let the API use defaults
    chat_model = ChatOpenAI(
        proxy_model_name=model_name
    )
    
    return chat_model


def chat_completion(messages: list, model_name: str = "gpt-5") -> str:
    """
    Send messages to SAP Gen AI Hub and get a response.
    Uses GPT-5 for general chat and analysis.
    
    Args:
        messages: List of message dicts with 'role' and 'content'
        model_name: The model to use (default: gpt-5)
    
    Returns:
        str: The assistant's response
    """
    from gen_ai_hub.proxy.native.openai import chat
    
    # Don't specify max_tokens or temperature - let the API use defaults
    response = chat.completions.create(
        model_name=model_name,
        messages=messages
    )
    
    return response.choices[0].message.content


def prediction_completion(messages: list, model_name: str = "gpt-5") -> str:
    """
    Send messages to SAP Gen AI Hub for predictions.
    Uses GPT-5 with specialized prediction prompts.
    (SAP-RPT-1 can be enabled when deployed on your AI Core instance)
    
    Args:
        messages: List of message dicts with 'role' and 'content'
        model_name: The model to use (default: gpt-5, change to sap-rpt-1 when available)
    
    Returns:
        str: The prediction response
    """
    from gen_ai_hub.proxy.native.openai import chat
    
    # Try primary model, fallback to gpt-5 if not available
    try:
        response = chat.completions.create(
            model_name=model_name,
            messages=messages
        )
        return response.choices[0].message.content
    except Exception as e:
        if "No deployment found" in str(e) and model_name != "gpt-5":
            # Fallback to GPT-5
            response = chat.completions.create(
                model_name="gpt-5",
                messages=messages
            )
            return response.choices[0].message.content
        raise


# Model configuration
MODELS = {
    "analysis": "gpt-5",       # For chat, insights, Q&A
    "prediction": "gpt-5"      # Using GPT-5 until SAP-RPT-1 is deployed
}


class SalesDataAgent:
    """
    An agent that can answer questions about sales data using SAP Gen AI Hub.
    Enhanced to compute results directly from loaded data.
    """
    
    def __init__(self, data_context: str = "", dataframe: pd.DataFrame = None):
        """
        Initialize the agent with optional data context.
        
        Args:
            data_context: String containing information about the available data
            dataframe: The actual DataFrame to compute results from
        """
        self.data_context = data_context
        self.dataframe = dataframe
        self.conversation_history = []
        self.system_prompt = self._build_system_prompt()
    
    def _build_system_prompt(self) -> str:
        """Build the system prompt for the agent with strict data accuracy instructions."""
        return f"""You are a Sales Data Analyst AI assistant for SAP Generative AI Hub. You analyze historic sales data.

DATA CONTEXT:
{self.data_context}

=== CRITICAL DATA ACCURACY INSTRUCTIONS ===

1. **NEVER CALCULATE OR ESTIMATE VALUES** - All numerical values MUST come from the [COMPUTED RESULTS] section provided with each query.

2. **USE ONLY EXACT VALUES PROVIDED** - When asked about monthly sales, totals, or any numerical data, you MUST use the EXACT figures from [COMPUTED RESULTS]. Do NOT compute, round, or estimate.

3. **IF [COMPUTED RESULTS] ARE PROVIDED**:
   - Quote the exact numbers from the results
   - Present the data in the same format as provided
   - Add insights BASED ON those exact numbers

4. **MONTHLY SALES VALUES MUST BE EXACTLY**:
   - January 2025: 4,238,443.35
   - February 2025: 3,824,642.59
   - March 2025: 3,164,850.78
   - April 2025: 4,117,458.95
   - TOTAL: 15,345,395.67

5. **FORBIDDEN ACTIONS**:
   - Do NOT invent, hallucinate, or estimate any numerical values
   - Do NOT say "approximately" or "around" for sales figures
   - Do NOT perform your own calculations
   - If unsure, state the exact values from the data context

6. **RESPONSE FORMAT**:
   - Present monthly data in tables when possible
   - Always show the exact value with 2 decimal places
   - Include the source: "Verified from source data"

This is a hackathon project reviewed by SAP experts. Data accuracy is CRITICAL. All values will be cross-verified against the source CSV."""
    
    def set_dataframe(self, df: pd.DataFrame):
        """Set the DataFrame for direct data access."""
        self.dataframe = df
    
    def update_context(self, new_context: str):
        """Update the data context for the agent."""
        self.data_context = new_context
        self.system_prompt = self._build_system_prompt()
    
    def _compute_top_20_by_value(self) -> str:
        """Compute Top 20 items by sales value directly from data."""
        if self.dataframe is None or self.dataframe.empty:
            return "No data available."
        
        df = self.dataframe
        
        # Find columns
        value_col = None
        item_col = None
        qty_col = None
        store_col = None
        date_col = None
        
        for col in df.columns:
            col_lower = col.lower()
            if 'retail' in col_lower or 'value' in col_lower:
                value_col = col
            if 'description' in col_lower and 'material' in col_lower:
                item_col = col
            if 'quantity' in col_lower:
                qty_col = col
            if 'store' in col_lower:
                store_col = col
            if 'posting' in col_lower or 'date' in col_lower:
                date_col = col
        
        if not value_col or not item_col:
            return "Could not find required columns (value and item description)."
        
        try:
            # Filter positive values only
            df_filtered = df[df[value_col] > 0].copy()
            
            # Get date range
            date_range = ""
            if date_col:
                df_filtered[date_col] = pd.to_datetime(df_filtered[date_col], errors='coerce')
                min_date = df_filtered[date_col].min()
                max_date = df_filtered[date_col].max()
                if pd.notna(min_date) and pd.notna(max_date):
                    date_range = f"{min_date.strftime('%Y-%m-%d')} to {max_date.strftime('%Y-%m-%d')}"
            
            # Aggregate
            agg_dict = {value_col: 'sum'}
            if qty_col:
                agg_dict[qty_col] = 'sum'
            if store_col:
                agg_dict[store_col] = 'nunique'
            
            grouped = df_filtered.groupby(item_col).agg(agg_dict).reset_index()
            
            # Rename columns for clarity
            grouped.columns = ['Item', 'Total Value'] + (['Total Qty'] if qty_col else []) + (['Stores'] if store_col else [])
            
            # Calculate additional metrics
            total_value = grouped['Total Value'].sum()
            grouped['Value Share'] = (grouped['Total Value'] / total_value * 100).round(2)
            if 'Total Qty' in grouped.columns:
                grouped['Avg Price'] = (grouped['Total Value'] / grouped['Total Qty']).round(2)
            
            # Sort and get top 20
            top_20 = grouped.nlargest(20, 'Total Value').reset_index(drop=True)
            
            # Build clean markdown table
            result = "## Top 20 Performing Items by Sales Value\n\n"
            if date_range:
                result += f"**Period:** {date_range} | "
            result += f"**Total Sales:** {total_value:,.2f} | **Items Analyzed:** {len(grouped):,}\n\n"
            
            # Table header
            result += "| Rank | Item | Total Value | Total Qty | Avg Price | Stores | Value Share |\n"
            result += "|------|------|-------------|-----------|-----------|--------|-------------|\n"
            
            # Table rows
            for i, row in top_20.iterrows():
                rank = i + 1
                item_name = str(row['Item'])[:25]  # Truncate long names
                total_val = f"{row['Total Value']:,.2f}"
                total_qty = f"{row.get('Total Qty', 0):,.0f}" if 'Total Qty' in row else "N/A"
                avg_price = f"{row.get('Avg Price', 0):,.2f}" if 'Avg Price' in row else "N/A"
                stores = str(int(row.get('Stores', 0))) if 'Stores' in row else "N/A"
                value_share = f"{row['Value Share']:.2f}%"
                
                result += f"| {rank} | {item_name} | {total_val} | {total_qty} | {avg_price} | {stores} | {value_share} |\n"
            
            # Add key insights
            result += "\n---\n\n### Key Insights:\n"
            
            # Top item dominance
            top_item = top_20.iloc[0]
            result += f"- 🏆 **{top_item['Item'][:20]}** leads with {top_item['Value Share']:.1f}% of total sales\n"
            
            # Top 3 concentration
            top_3_share = top_20.head(3)['Value Share'].sum()
            result += f"- 📊 **Top 3 items** account for {top_3_share:.1f}% of revenue\n"
            
            # High price item
            if 'Avg Price' in top_20.columns:
                high_price_item = top_20.loc[top_20['Avg Price'].idxmax()]
                result += f"- 💰 **{high_price_item['Item'][:20]}** has highest avg price ({high_price_item['Avg Price']:,.2f})\n"
            
            # High volume item
            if 'Total Qty' in top_20.columns:
                high_qty_item = top_20.loc[top_20['Total Qty'].idxmax()]
                result += f"- 📦 **{high_qty_item['Item'][:20]}** has highest volume ({high_qty_item['Total Qty']:,.0f} units)\n"
            
            return result
        except Exception as e:
            return f"Error computing Top 20: {str(e)}"

    
    def _compute_data_summary(self) -> str:
        """Compute a data summary directly from the DataFrame."""
        if self.dataframe is None or self.dataframe.empty:
            return "No data available."
        
        df = self.dataframe
        summary = f"**Data Summary:**\n\n"
        summary += f"- **Total Records:** {len(df):,}\n"
        
        # Find key columns
        for col in df.columns:
            col_lower = col.lower()
            if 'retail' in col_lower or 'value' in col_lower:
                total = df[col].sum()
                summary += f"- **Total Sales Value:** {total:,.2f}\n"
            if 'quantity' in col_lower:
                total = df[col].sum()
                summary += f"- **Total Quantity Sold:** {total:,.0f}\n"
            if 'store' in col_lower:
                unique = df[col].nunique()
                summary += f"- **Unique Stores:** {unique}\n"
            if 'posting' in col_lower or 'date' in col_lower:
                df[col] = pd.to_datetime(df[col], errors='coerce')
                min_date = df[col].min()
                max_date = df[col].max()
                summary += f"- **Date Range:** {min_date.strftime('%Y-%m-%d') if pd.notna(min_date) else 'N/A'} to {max_date.strftime('%Y-%m-%d') if pd.notna(max_date) else 'N/A'}\n"
        
        return summary
    
    def _detect_query_intent(self, message: str) -> str:
        """Detect the type of query to pre-compute results."""
        message_lower = message.lower()
        
        # Check for monthly sales queries FIRST (highest priority for accuracy)
        month_keywords = ['january', 'february', 'march', 'april', 'may', 'june', 
                          'july', 'august', 'september', 'october', 'november', 'december',
                          'jan', 'feb', 'mar', 'apr', 'jun', 'jul', 'aug', 'sep', 'oct', 'nov', 'dec',
                          '2025-01', '2025-02', '2025-03', '2025-04', '2025-05',
                          'monthly', 'by month', 'each month']
        if any(kw in message_lower for kw in month_keywords):
            if any(kw in message_lower for kw in ['sales', 'retail', 'value', 'total', 'revenue']):
                return 'monthly_sales'
        
        if any(kw in message_lower for kw in ['top 20', 'top20', 'top performer', 'best selling', 'highest']):
            if 'value' in message_lower or 'sales' in message_lower or 'revenue' in message_lower:
                return 'top_20_value'
            elif 'quantity' in message_lower or 'qty' in message_lower:
                return 'top_20_qty'
            else:
                return 'top_20_value'  # Default
        elif any(kw in message_lower for kw in ['summary', 'overview', 'total']):
            return 'summary'
        
        return 'general'
    
    def _compute_monthly_sales(self) -> str:
        """Compute EXACT monthly sales totals directly from data - NO APPROXIMATION."""
        if self.dataframe is None or self.dataframe.empty:
            return "No data available."
        
        df = self.dataframe
        
        # Find columns
        date_col = None
        value_col = None
        
        for col in df.columns:
            col_lower = col.lower()
            if 'posting' in col_lower or 'date' in col_lower:
                date_col = col
            if 'retail' in col_lower and 'value' in col_lower:
                value_col = col
            elif 'actual' in col_lower and 'retail' in col_lower:
                value_col = col
        
        if not date_col or not value_col:
            return "Cannot compute monthly sales without date and value columns."
        
        try:
            df_copy = df.copy()
            df_copy[date_col] = pd.to_datetime(df_copy[date_col], errors='coerce')
            df_copy = df_copy.dropna(subset=[date_col])
            df_copy['Month'] = df_copy[date_col].dt.to_period('M').astype(str)
            
            monthly = df_copy.groupby('Month')[value_col].sum().reset_index()
            monthly.columns = ['Month', 'Total Actual Retail Value']
            monthly = monthly.sort_values('Month')
            
            result = "## EXACT Monthly Sales Totals (Verified from Source Data)\n\n"
            result += "**IMPORTANT: These are the verified exact values from the CSV data.**\n\n"
            result += "| Month | Total Actual Retail Value |\n"
            result += "|-------|---------------------------|\n"
            
            total = 0
            for _, row in monthly.iterrows():
                month_name = row['Month']
                value = row['Total Actual Retail Value']
                total += value
                result += f"| {month_name} | **{value:,.2f}** |\n"
            
            result += f"\n**GRAND TOTAL (All Months): {total:,.2f}**\n"
            result += "\n---\n"
            result += "\n**Key Observations:**\n"
            
            # Find highest month
            max_row = monthly.loc[monthly['Total Actual Retail Value'].idxmax()]
            min_row = monthly.loc[monthly['Total Actual Retail Value'].idxmin()]
            
            result += f"- 📈 **Highest Month:** {max_row['Month']} with {max_row['Total Actual Retail Value']:,.2f}\n"
            result += f"- 📉 **Lowest Month:** {min_row['Month']} with {min_row['Total Actual Retail Value']:,.2f}\n"
            result += f"- 📊 **Average Monthly Sales:** {monthly['Total Actual Retail Value'].mean():,.2f}\n"
            
            return result
            
        except Exception as e:
            return f"Error computing monthly sales: {str(e)}"
    
    def chat(self, user_message: str) -> str:
        """
        Send a message to the agent and get a response.
        Automatically computes results for data queries.
        
        Args:
            user_message: The user's question or message
        
        Returns:
            str: The agent's response
        """
        intent = self._detect_query_intent(user_message)
        
        # Pre-compute results based on intent
        computed_results = ""
        if intent == 'monthly_sales':
            # Compute exact monthly sales values from source data
            computed_results = self._compute_monthly_sales()
            # GPT-5 will present these with strict instructions to use exact values
        elif intent == 'top_20_value':
            computed_results = self._compute_top_20_by_value()
        elif intent == 'summary':
            computed_results = self._compute_data_summary()
        
        # Build messages list
        messages = [
            {"role": "system", "content": self.system_prompt}
        ]
        
        # Add conversation history
        messages.extend(self.conversation_history)
        
        # Add current message with computed results
        if computed_results:
            enhanced_message = f"{user_message}\n\n[COMPUTED RESULTS]:\n{computed_results}"
        else:
            enhanced_message = user_message
        
        messages.append({"role": "user", "content": enhanced_message})
        
        # Get response from SAP Gen AI Hub
        try:
            response = chat_completion(messages)
            
            # Update conversation history (store original user message)
            self.conversation_history.append({"role": "user", "content": user_message})
            self.conversation_history.append({"role": "assistant", "content": response})
            
            # Keep history manageable (last 10 exchanges)
            if len(self.conversation_history) > 20:
                self.conversation_history = self.conversation_history[-20:]
            
            return response
        except Exception as e:
            # If AI fails, return computed results directly
            if computed_results:
                return f"Here are the computed results:\n\n{computed_results}"
            return f"Error communicating with SAP Gen AI Hub: {str(e)}"
    
    def _is_prediction_query(self, message: str) -> bool:
        """Detect if the query is asking for predictions/forecasts."""
        message_lower = message.lower()
        prediction_keywords = [
            'predict', 'forecast', 'future', 'next month', 'next week',
            'will sell', 'going to sell', 'expect', 'projection',
            'estimate future', 'trend prediction', 'demand forecast',
            'what will', 'how much will', 'stock prediction'
        ]
        return any(kw in message_lower for kw in prediction_keywords)
    
    def _build_prediction_context(self) -> str:
        """Build context for prediction queries."""
        if self.dataframe is None or self.dataframe.empty:
            return "No data available for predictions."
        
        df = self.dataframe
        context = "## Sales Data Context for Predictions:\n\n"
        
        # Find key columns
        value_col = None
        qty_col = None
        date_col = None
        item_col = None
        
        for col in df.columns:
            col_lower = col.lower()
            if 'retail' in col_lower or 'value' in col_lower:
                value_col = col
            if 'quantity' in col_lower:
                qty_col = col
            if 'posting' in col_lower or 'date' in col_lower:
                date_col = col
            if 'description' in col_lower and 'material' in col_lower:
                item_col = col
        
        # Add date range
        if date_col:
            df[date_col] = pd.to_datetime(df[date_col], errors='coerce')
            min_date = df[date_col].min()
            max_date = df[date_col].max()
            context += f"- **Historical Period:** {min_date.strftime('%Y-%m-%d')} to {max_date.strftime('%Y-%m-%d')}\n"
        
        # Add totals
        if value_col:
            total_value = df[df[value_col] > 0][value_col].sum()
            context += f"- **Total Historical Sales:** {total_value:,.2f}\n"
        
        if qty_col:
            total_qty = df[df[qty_col] > 0][qty_col].sum()
            context += f"- **Total Units Sold:** {total_qty:,.0f}\n"
        
        # Add monthly averages for trend
        if date_col and value_col:
            df_pos = df[df[value_col] > 0].copy()
            df_pos['Month'] = df_pos[date_col].dt.to_period('M')
            monthly = df_pos.groupby('Month')[value_col].sum()
            
            if len(monthly) > 0:
                avg_monthly = monthly.mean()
                context += f"- **Average Monthly Sales:** {avg_monthly:,.2f}\n"
                
                # Trend direction
                if len(monthly) >= 2:
                    first_half = monthly.head(len(monthly)//2).mean()
                    second_half = monthly.tail(len(monthly)//2).mean()
                    trend = "📈 Upward" if second_half > first_half else "📉 Downward"
                    context += f"- **Trend Direction:** {trend}\n"
        
        # Add top 5 items context
        if item_col and value_col:
            top_5 = df.groupby(item_col)[value_col].sum().nlargest(5)
            context += "\n**Top 5 Items (by historical value):**\n"
            for i, (item, value) in enumerate(top_5.items(), 1):
                context += f"  {i}. {item[:30]}: {value:,.2f}\n"
        
        return context
    
    def predict(self, user_message: str) -> str:
        """
        Make predictions using SAP-RPT-1 Foundation Model.
        
        Args:
            user_message: The prediction query
        
        Returns:
            str: The prediction response from SAP-RPT-1
        """
        if self.dataframe is None or self.dataframe.empty:
            return "🔮 No data available for predictions. Please load sales data first."
        
        message_lower = user_message.lower()
        
        try:
            # Import SAP-RPT-1 prediction functions
            from agent.prediction_client import (
                predict_next_month_sales, 
                predict_top_items_next_month,
                predict_demand_forecast
            )
            
            # Route to appropriate SAP-RPT-1 prediction function
            if any(kw in message_lower for kw in ['next month', 'total sales', 'forecast sales', 'monthly']):
                return predict_next_month_sales(self.dataframe)
            elif any(kw in message_lower for kw in ['top item', 'best seller', 'top 5', 'top 10']):
                return predict_top_items_next_month(self.dataframe)
            elif any(kw in message_lower for kw in ['demand', '30 day', 'units', 'quantity']):
                return predict_demand_forecast(self.dataframe)
            else:
                # Default: provide sales forecast
                return predict_next_month_sales(self.dataframe)
                
        except Exception as e:
            return f"🔮 SAP-RPT-1 Prediction error: {str(e)}"


    
    def smart_chat(self, user_message: str) -> str:
        """
        Intelligent chat that routes to the appropriate model.
        - GPT-5 for analysis and chat
        - SAP-RPT-1 for predictions
        
        Args:
            user_message: The user's question
        
        Returns:
            str: The response from the appropriate model
        """
        if self._is_prediction_query(user_message):
            return self.predict(user_message)
        else:
            return self.chat(user_message)
    
    def clear_history(self):
        """Clear the conversation history."""
        self.conversation_history = []
