from dotenv import load_dotenv
import asyncio
import re
import os
import json
from typing import Dict, Any, List
from openai import OpenAI
from agents import Agent, Runner, trace
import agent_tools

load_dotenv()

# Initialize OpenAI client (keep same models as env var)
openai_api_key = os.getenv("OPENAI_API_KEY")
if not openai_api_key:
    raise ValueError("OPENAI_API_KEY environment variable is required")

# Optional: small default request configuration to bias concise answers
openai_client = OpenAI(api_key=openai_api_key, timeout=30)

# Helper: extract http/https links from text
def extract_links(text: str) -> List[str]:
    if not text:
        return []
    pattern = r"https?://[^\s'\"<>]+"
    return re.findall(pattern, text)

# Create specialized agents for different tasks (same models)
MODEL = os.getenv("OPENAI_MODEL", "gpt-5-nano")
DEFAULT_AGENT_KW = {"model": MODEL}

knowledge_agent = Agent(
    name="knowledge_agent",
    model=MODEL,
    instructions=(
        "You are a knowledge agent specialized in searching and retrieving information "
        "from the climbing knowledge base (RAG). Use get_climb_info and other RAG tools. "
        "When returning results, keep them concise and include any HTTP links provided by the RAG DB."
    ),
    tools=[agent_tools.get_climb_info]
)

climb_agent = Agent(
    name="climb_agent",
    model=MODEL,
    instructions=(
        "You are a climb information agent. Use get_climb_info to retrieve climb details from the RAG DB. "
        "Always include any HTTP links returned by the RAG DB. Keep the answer short but informative."
    ),
    tools=[agent_tools.get_climb_info]
)

risk_agent = Agent(
    name="risk_agent",
    model=MODEL,
    instructions=(
        "You are a risk assessment agent. Use assess_climb_risk and get_climb_info and combine weather/data. "
        "Return a short risk summary and include any relevant RAG HTTP links."
    ),
    tools=[agent_tools.assess_climb_risk, agent_tools.get_climb_info]
)

gear_agent = Agent(
    name="gear_agent",
    model=MODEL,
    instructions=(
        "You are a gear recommendation agent. Use get_gear_recommendations and climb info. "
        "Provide a concise gear list and include RAG HTTP links if available."
    ),
    tools=[agent_tools.get_gear_recommendations, agent_tools.get_climb_info]
)

training_agent = Agent(
    name="training_agent",
    model=MODEL,
    instructions=(
        "You are a climbing trainer. Use get_climb_info to tailor short training tips. "
        "Keep the plan concise and link to RAG resources when present."
    ),
    tools=[agent_tools.get_climb_info]
)

knowledge_tool = knowledge_agent.as_tool(
    tool_name="knowledge_agent",
    tool_description="Search the knowledge base for climbs, weather, or techniques."
)

climb_tool = climb_agent.as_tool(
    tool_name="climb_agent",
    tool_description="Get detailed information about specific climbs from the RAG DB."
)

risk_tool = risk_agent.as_tool(
    tool_name="risk_agent",
    tool_description="Assess climbing risks using climb and weather data."
)

gear_tool = gear_agent.as_tool(
    tool_name="gear_agent",
    tool_description="Recommend gear for climbs."
)

training_tool = training_agent.as_tool(
    tool_name="training_agent",
    tool_description="Provide concise training and tips for climbing types."
)

# Main orchestrator agent instructions tightened for brevity and link requirement
orchestrator_agent = Agent(
    name="orchestrator",
    model=MODEL,
    instructions=(
        "You are a helpful climbing assistant. MUST use climb_tool before proposing a climb and only propose climbs from the RAG DB. "
        "Provide a concise, helpful answer (aim for clarity). Always include any HTTP links present in tool outputs as a 'links' list. "
        "You have these specialized tools: knowledge_agent, climb_agent, risk_agent, gear_agent, training_agent. "
        "If no RAG links exist, return an empty 'links' array."
    ),
    tools=[knowledge_tool, climb_tool, risk_tool, gear_tool, training_tool]
)

# Core conversation handler (async)
async def handle_conversation(message: str, conversation_history: List[Dict[str, str]] = None) -> Dict[str, Any]:
    """
    Returns a dict with:
      - response_text: assistant reply (string)
      - links: list of http(s) links found
    """
    try:
        # Build conversation context
        messages = []
        if conversation_history:
            messages.extend(conversation_history)
        messages.append({"role": "user", "content": message})

        # Run orchestrator
        run_result = await Runner.run(orchestrator_agent, messages)

        # Extract candidate response text and tool outputs
        response_text = ""
        collected_text = ""

        if hasattr(run_result, "final_output") and run_result.final_output:
            response_text = str(run_result.final_output)
            collected_text += response_text + " "
        elif hasattr(run_result, "messages") and run_result.messages:
            assistant_parts = []
            for msg in run_result.messages:
                if getattr(msg, "role", "") == "assistant":
                    assistant_parts.append(getattr(msg, "content", "") or "")
            response_text = "\n".join(assistant_parts).strip()
            collected_text += response_text + " "
        elif hasattr(run_result, "content"):
            response_text = str(run_result.content)
            collected_text += response_text + " "
        elif isinstance(run_result, str):
            response_text = run_result
            collected_text += response_text + " "

        # Collect raw tool outputs for link extraction
        raw_text_sources = []
        if hasattr(run_result, "raw_responses") and run_result.raw_responses:
            for r in run_result.raw_responses:
                try:
                    raw_text_sources.append(str(r))
                except Exception:
                    pass
        if hasattr(run_result, "tool_responses") and run_result.tool_responses:
            for tr in run_result.tool_responses:
                try:
                    raw_text_sources.append(json.dumps(tr) if not isinstance(tr, str) else str(tr))
                except Exception:
                    raw_text_sources.append(str(tr))

        collected_text += " ".join(raw_text_sources)

        # Attempt to parse JSON tool outputs (if any) for explicit 'links' or 'text'
        links = []
        for src in raw_text_sources:
            try:
                parsed = json.loads(src)
                if isinstance(parsed, dict):
                    if parsed.get("links") and isinstance(parsed.get("links"), list):
                        links.extend(parsed.get("links"))
                    if parsed.get("text"):
                        collected_text += " " + str(parsed.get("text"))
            except Exception:
                # not JSON -- ignore
                pass

        # Fallback: regex-based link extraction
        if not links:
            links = extract_links(collected_text)

        # Dedupe links preserving order
        links = list(dict.fromkeys(links))


        return {
            "response_text": response_text or "I couldn't generate a helpful response.",
            "links": links
        }

    except Exception as e:
        import traceback
        error_trace = traceback.format_exc()
        print(f"Error in handle_conversation: {error_trace}")
        return {
            "response_text": f"I encountered an error processing your request: {str(e)}",
            "links": []
        }

# Lambda handler — runs the async coroutine synchronously and returns compact JSON
def lambda_handler(event: Dict[str, Any], context: Any = None) -> Dict[str, Any]:
    try:
        # Parse request body
        if isinstance(event.get("body"), str):
            body = json.loads(event["body"])
        else:
            body = event.get("body", event)

        message = body.get("message", "")
        conversation_history = body.get("conversation_history", [])

        if not message:
            return {
                "statusCode": 400,
                "headers": {"Content-Type": "application/json", "Access-Control-Allow-Origin": "*"},
                "body": json.dumps({"error": "Message is required"})
            }

        # Run the async handler synchronously in Lambda
        result = asyncio.run(handle_conversation(message, conversation_history))

        return {
            "statusCode": 200,
            "headers": {"Content-Type": "application/json", "Access-Control-Allow-Origin": "*"},
            "body": json.dumps(result)
        }

    except Exception as e:
        import traceback
        error_trace = traceback.format_exc()
        print(f"Error in lambda_handler: {error_trace}")
        return {
            "statusCode": 500,
            "headers": {"Content-Type": "application/json", "Access-Control-Allow-Origin": "*"},
            "body": json.dumps({
                "error": str(e),
                "response_text": "I encountered an error processing your request.",
                "links": []
            })
        }
