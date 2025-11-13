"""
Gradio UI for testing the multi-pitch chatbot
"""
import os
import requests
import gradio as gr
from dotenv import load_dotenv

load_dotenv(override=True)

# Configuration
API_GATEWAY_URL = os.getenv("API_GATEWAY_URL", "http://localhost:8000")
LOCAL_ORCHESTRATOR = os.getenv("LOCAL_ORCHESTRATOR", "true").lower() == "true"

# For local development, import the orchestrator directly
if LOCAL_ORCHESTRATOR:
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
    from orchestrator import handle_conversation


async def chat_with_bot(message, history):
    """
    Chat function for Gradio interface
    
    Args:
        message: User's message
        history: Conversation history from Gradio
    
    Returns:
        Tuple of (empty_message, updated_history) for Gradio
    """
    try:
        if LOCAL_ORCHESTRATOR:
            # Use local orchestrator directly
            # Convert Gradio history format to our format
            conversation_history = []
            if history:
                for human_msg, ai_msg in history:
                    conversation_history.append({"role": "user", "content": human_msg})
                    conversation_history.append({"role": "assistant", "content": ai_msg})
            
            response = await handle_conversation(message, conversation_history)
            # Append new messages to history and return empty message for input
            history.append((message, response))
            return "", history
        else:
            # Call API Gateway
            # Convert Gradio history format
            conversation_history = []
            if history:
                for human_msg, ai_msg in history:
                    conversation_history.append({"role": "user", "content": human_msg})
                    conversation_history.append({"role": "assistant", "content": ai_msg})
            
            # Make API call to API Gateway
            import requests
            payload = {
                "message": message,
                "conversation_history": conversation_history
            }
            response = requests.post(API_GATEWAY_URL, json=payload)
            response.raise_for_status()
            result = response.json()
            response_text = result.get("response", "I apologize, but I couldn't generate a response.")
            
            # Append new messages to history and return empty message for input
            history.append((message, response_text))
            return "", history
    
    except Exception as e:
        error_msg = f"I encountered an error: {str(e)}"
        # Still append to history for error display
        if history is None:
            history = []
        history.append((message, error_msg))
        return "", history


def create_ui():
    """Create and launch the Gradio UI"""
    
    # Custom CSS for better styling
    css = """
    .gradio-container {
        max-width: 900px !important;
        margin: auto;
    }
    .chat-message {
        padding: 10px;
        margin: 5px 0;
        border-radius: 5px;
    }
    """
    
    with gr.Blocks(css=css, title="Multi-Pitch Climbing Chatbot") as demo:
        gr.Markdown("""
        # 🧗 Multi-Pitch Climbing Chatbot
        
        Ask me anything about:
        - Climbing routes and grades
        - Weather forecasts
        - Risk assessments
        - Gear recommendations
        - Climbing techniques and safety
        
        **Note:** Make sure you've run the ingestion script first to populate the vector store!
        """)
        
        chatbot = gr.Chatbot(
            label="Conversation",
            height=500,
            show_label=True
        )
        
        msg = gr.Textbox(
            label="Your Message",
            placeholder="Ask me about climbs, weather, gear, or climbing techniques...",
            lines=2
        )
        
        with gr.Row():
            submit_btn = gr.Button("Send", variant="primary")
            clear_btn = gr.Button("Clear")
        
        # Examples
        gr.Examples(
            examples=[
                "What climbs are available in Gower, Wales?",
                "Tell me about multi-pitch climbing safety",
                "What gear do I need for trad climbing?",
                "How do I assess weather conditions for climbing?",
                "What are the risks of tidal climbing?"
            ],
            inputs=msg
        )
        
        # Event handlers
        msg.submit(chat_with_bot, [msg, chatbot], [msg, chatbot]).then(
            lambda: "", None, msg
        )
        submit_btn.click(chat_with_bot, [msg, chatbot], [msg, chatbot]).then(
            lambda: "", None, msg
        )
        clear_btn.click(lambda: ([], ""), None, [chatbot, msg])
    
    return demo


if __name__ == "__main__":
    print("Starting Multi-Pitch Climbing Chatbot UI...")
    print(f"API Gateway URL: {API_GATEWAY_URL}")
    print(f"Local Orchestrator: {LOCAL_ORCHESTRATOR}")
    
    demo = create_ui()
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False
    )
