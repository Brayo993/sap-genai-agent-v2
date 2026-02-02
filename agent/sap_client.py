"""
SAP Generative AI Hub Client
Connects to SAP AI Core and provides chat completion using GPT-5
"""
import os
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
    """
    
    def __init__(self, data_context: str = ""):
        """
        Initialize the agent with optional data context.
        
        Args:
            data_context: String containing information about the available data
        """
        self.data_context = data_context
        self.conversation_history = []
        self.system_prompt = self._build_system_prompt()
    
    def _build_system_prompt(self) -> str:
        """Build the system prompt for the agent."""
        return f"""You are a helpful Sales Data Analyst AI assistant. You help users understand and analyze historic sales data.

You have access to the following data context:
{self.data_context}

When answering questions:
1. Be specific and use data from the provided context
2. If asked about Top 20 items, explain the methodology used
3. Provide insights and recommendations when appropriate
4. If you don't have enough information, ask clarifying questions

Always be professional and helpful."""
    
    def update_context(self, new_context: str):
        """Update the data context for the agent."""
        self.data_context = new_context
        self.system_prompt = self._build_system_prompt()
    
    def chat(self, user_message: str) -> str:
        """
        Send a message to the agent and get a response.
        
        Args:
            user_message: The user's question or message
        
        Returns:
            str: The agent's response
        """
        # Build messages list
        messages = [
            {"role": "system", "content": self.system_prompt}
        ]
        
        # Add conversation history
        messages.extend(self.conversation_history)
        
        # Add current message
        messages.append({"role": "user", "content": user_message})
        
        # Get response from SAP Gen AI Hub
        try:
            response = chat_completion(messages)
            
            # Update conversation history
            self.conversation_history.append({"role": "user", "content": user_message})
            self.conversation_history.append({"role": "assistant", "content": response})
            
            # Keep history manageable (last 10 exchanges)
            if len(self.conversation_history) > 20:
                self.conversation_history = self.conversation_history[-20:]
            
            return response
        except Exception as e:
            return f"Error communicating with SAP Gen AI Hub: {str(e)}"
    
    def clear_history(self):
        """Clear the conversation history."""
        self.conversation_history = []
