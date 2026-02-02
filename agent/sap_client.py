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
    
    Args:
        messages: List of message dicts with 'role' and 'content'
        model_name: The model to use
    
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
        """Build the system prompt for the agent."""
        return f"""You are a helpful Sales Data Analyst AI assistant. You help users understand and analyze historic sales data.

You have access to the following data context:
{self.data_context}

IMPORTANT: When asked about Top 20 items or data analysis, the system will automatically compute 
the actual results and provide them to you. You should present these computed results clearly 
and provide insights about them.

When answering questions:
1. Be specific and use data from the provided context and computed results
2. Present Top 20 results in a clean, formatted table
3. Provide insights and recommendations when appropriate
4. If computed results are provided, summarize key findings

Always be professional and helpful."""
    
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
        
        if not value_col or not item_col:
            return "Could not find required columns (value and item description)."
        
        try:
            # Filter positive values only
            df_filtered = df[df[value_col] > 0].copy()
            
            # Aggregate
            agg_dict = {value_col: 'sum'}
            if qty_col:
                agg_dict[qty_col] = 'sum'
            if store_col:
                agg_dict[store_col] = 'nunique'
            
            grouped = df_filtered.groupby(item_col).agg(agg_dict).reset_index()
            
            # Calculate additional metrics
            total_value = df_filtered[value_col].sum()
            grouped['Value Share %'] = (grouped[value_col] / total_value * 100).round(2)
            if qty_col and qty_col in grouped.columns:
                grouped['Avg Price'] = (grouped[value_col] / grouped[qty_col]).round(2)
            
            # Sort and get top 20
            top_20 = grouped.nlargest(20, value_col)
            
            # Format as string table
            result = "**Top 20 Items by Sales Value:**\n\n"
            result += "| Rank | Item | Total Value | "
            if qty_col and qty_col in grouped.columns:
                result += "Total Qty | Avg Price | "
            if store_col and store_col in grouped.columns:
                result += "Stores | "
            result += "Value Share |\n"
            result += "|------|------|-------------|"
            if qty_col and qty_col in grouped.columns:
                result += "-----------|-----------|"
            if store_col and store_col in grouped.columns:
                result += "--------|"
            result += "-------------|\n"
            
            for i, row in enumerate(top_20.itertuples(), 1):
                item_name = getattr(row, item_col.replace(' ', '_').replace('(', '').replace(')', ''))[:40] if hasattr(row, item_col.replace(' ', '_').replace('(', '').replace(')', '')) else str(row[1])[:40]
                result += f"| {i} | {item_name} | {row[2]:,.2f} | "
                col_idx = 3
                if qty_col and qty_col in grouped.columns:
                    qty_val = row[col_idx]
                    col_idx += 1
                    if store_col and store_col in grouped.columns:
                        store_val = row[col_idx]
                        col_idx += 1
                    else:
                        store_val = None
                    result += f"{qty_val:,.0f} | {row[-2]:,.2f} | "
                    if store_val is not None:
                        result += f"{store_val} | "
                else:
                    if store_col and store_col in grouped.columns:
                        result += f"{row[col_idx]} | "
                        col_idx += 1
                result += f"{row[-1]:.2f}% |\n"
            
            result += f"\n**Total Sales Value in Scope:** {total_value:,.2f}"
            result += f"\n**Number of Items Analyzed:** {len(grouped):,}"
            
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
        """Detect what kind of query the user is asking."""
        message_lower = message.lower()
        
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
        if intent == 'top_20_value':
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
    
    def clear_history(self):
        """Clear the conversation history."""
        self.conversation_history = []
