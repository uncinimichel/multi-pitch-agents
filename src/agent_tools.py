import os
import urllib.parse
import json
import traceback

from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings 
from agents import function_tool


# --- Configuration ---
CHROMA_PATH = os.environ.get("CHROMA_PATH", "chroma_db")
EMBEDDING_MODEL_NAME = os.environ.get("EMBEDDING_MODEL_NAME", "text-embedding-3-small")
DATA_DIR = os.environ.get("DATA_DIR", "data")
openai_api_key = os.environ.get("OPENAI_API_KEY")

# --- RAG Setup: Initialize Chroma DB with OpenAIEmbeddings ---
if not openai_api_key:
    print("Warning: OPENAI_API_KEY not found. RAG will fail.")
    raise ValueError("OPENAI_API_KEY is required for OpenAIEmbeddings")

print("Initializing Chroma Vector Store with OpenAIEmbeddings...")

openai_embeddings = OpenAIEmbeddings(
    model=EMBEDDING_MODEL_NAME, 
    openai_api_key=openai_api_key
)

vectorstore = Chroma(
    persist_directory=CHROMA_PATH, 
    embedding_function=openai_embeddings 
)
retriever = vectorstore.as_retriever()
print("Chroma RAG system initialized successfully with OpenAIEmbeddings.")

# --- Internal Utility to Load Structured Data ---
def _get_structured_climb_data(climb_id: int) -> dict | None:
    """Helper to find structured climb data by id, merging weather info."""
    try:
        climbs_path = os.path.join(DATA_DIR, "climbs.json")
        weather_path = os.path.join(DATA_DIR, "weather.json")

        # Load climbs, ensuring file exists
        if not os.path.exists(climbs_path):
            print(f"Error: climbs.json not found at {climbs_path}")
            return None

        with open(climbs_path, 'r') as f:
            climb_data_all = json.load(f).get('climbs', [])

        # Load weather, ensuring file exists
        if not os.path.exists(weather_path):
            print(f"Warning: weather.json not found at {weather_path}")
            weather_map = {}
        else:
            with open(weather_path, 'r') as f:
                weather_data_all = json.load(f)
                # Expect a list of weather entries with 'climbId'
                weather_map = {item['climbId']: item for item in weather_data_all}

        # Find the climb
        climb = next((c for c in climb_data_all if c.get('id', -1) == climb_id), None)

        if climb:
            climb_id_val = climb['id']
            climb_info = climb.copy()
            climb_info['weather'] = weather_map.get(climb_id_val, {})
            return climb_info

        print(f'Climb {climb_id} not found')
        return None

    except Exception as e:
        print(f"Error loading structured data: {e}")
        traceback.print_exc()
        return None
# Part 2/3

@function_tool
def get_climb_info(query: str, source_filter: str) -> str:
    """
    Agent Tool (Serves Agents: Knowledge, Compendium, Weather)
    Returns a JSON string: { "text": "<concise retrieved context>", "links": ["https://..."] }
    """
    print(f"RAG Query: '{query}' with filter: '{source_filter}'")
    if retriever is None or vectorstore is None:
        payload = {"text": "RAG system initialization failed. Cannot perform retrieval.", "links": []}
        return json.dumps(payload)

    try:
        metadata_filter = {}
        if source_filter == 'compendium':
            metadata_filter = {"source_type": "compendium_knowledge"}
        elif source_filter in ['climbs', 'weather']:
            # match whatever source key you used when ingesting (example: 'climb_data.json')
            metadata_filter = {"source": "climb_data.json"}
        elif source_filter == 'website':
            metadata_filter = {"source_type": "website"}

        # similarity_search_with_score returns list of (doc, score)
        results_with_score = vectorstore.similarity_search_with_score(
            query=query,
            k=5,
            filter=metadata_filter if metadata_filter else None
        )
        print(f"results_with_score: {results_with_score}")

        if not results_with_score:
            payload = {"text": f"No relevant information found in the RAG for the query: '{query}'.", "links": []}
            return json.dumps(payload)

        parts = []
        links = []
        for doc, score in results_with_score:
            # prefer explicit metadata fields
            src = doc.metadata.get('source') or doc.metadata.get('source_type') or doc.metadata.get('title') or 'Unknown Source'
            url = doc.metadata.get('url') or doc.metadata.get('link') or doc.metadata.get('source_url')
            if url:
                links.append(url)

            parts.append(f"{src} (score={score:.3f}): {doc.page_content.strip()}")

        text = "RETRIEVED CONTEXT:\n" + "\n---\n".join(parts)
        # dedupe links preserving order
        deduped_links = list(dict.fromkeys(links))
        payload = {"text": text, "links": deduped_links}
        return json.dumps(payload)

    except Exception as e:
        print(f"Error during Chroma retrieval: {e}")
        traceback.print_exc()
        payload = {"text": "RAG retrieval failed due to an error during vector search.", "links": []}
        return json.dumps(payload)
# Part 3/3

@function_tool
def assess_climb_risk(climb_name: str, climb_id: int) -> str:
    """
    Returns JSON string: { "text": "<risk summary>", "links": [...] }
    Uses _get_structured_climb_data and attaches climb url if present.
    """
    print(f"Risk Assessment Query: '{climb_name}' with climb_id: '{climb_id}'")
    climb_data = _get_structured_climb_data(climb_id)

    if not climb_data:
        payload = {"text": f"Climb '{climb_name}', id '{climb_id}' not found in structured data. Cannot assess specific risk.", "links": []}
        return json.dumps(payload)

    risk_flags = []

    if climb_data.get('tidal'):
        risk_flags.append("- Tidal Route Warning: Requires careful checking of tide times.")
    if climb_data.get('abseil'):
        risk_flags.append("- Abseil Descent Warning: The descent requires an abseil.")
    if climb_data.get('looseRock'):
        risk_flags.append("- Loose Rock Hazard: Be vigilant about rockfall.")

    weather = climb_data.get('weather', {}).get('currently')
    if weather:
        precip_prob = weather.get('precipProbability', 0)
        if precip_prob >= 0.7:
            risk_flags.append(f"- High Rain Risk (Today): Precipitation probability is {precip_prob*100:.0f}%.")

    if risk_flags:
        risk_summary = f"RISK ASSESSMENT FOR {climb_name.upper()} ({climb_data.get('cliff', 'Unknown')}):\n" + "\n".join(risk_flags)
    else:
        risk_summary = f"RISK ASSESSMENT FOR {climb_name.upper()}: No critical objective or current weather hazards identified."

    # Attach a link if available (climb record can include 'url' field)
    links = []
    url = climb_data.get('url') or climb_data.get('link')
    if url:
        links.append(url)

    payload = {"text": risk_summary, "links": links}
    return json.dumps(payload)


@function_tool
def get_gear_recommendations(climb_name: str, climb_id: int) -> str:
    """
    Returns JSON string: { "text": "<gear notes>", "links": [...] }
    """
    print(f"Gear Recommendation Query: '{climb_name}' with climb_id: '{climb_id}'")
    climb_data = _get_structured_climb_data(climb_id)

    if not climb_data:
        payload = {"text": f"Climb '{climb_name}' not found in structured data.", "links": []}
        return json.dumps(payload)

    gear_notes = []
    gear_notes.append(f"- Route Grade: {climb_data.get('originalGrade', 'N/A')}.")

    if climb_data.get('abseil'):
        gear_notes.append("- Descent: Abseil required. Bring two half ropes or one 70m rope.")
    if climb_data.get('traverse'):
        gear_notes.append("- Rope Drag: This route includes a traverse. Use long runners.")
    if climb_data.get('pitches') and climb_data['pitches'] > 4:
        gear_notes.append("- Efficiency: Bring a Guide Mode belay device and extra quickdraws.")

    if len(gear_notes) <= 1:
        text = f"No special gear notes found for {climb_name}. Recommend a standard rack for the grade."
    else:
        text = f"CLIMB-SPECIFIC GEAR NOTES FOR {climb_name.upper()}:\n" + "\n".join(gear_notes)

    # Attach climb URL if present
    links = []
    url = climb_data.get('url') or climb_data.get('link')
    if url:
        links.append(url)

    payload = {"text": text, "links": links}
    return json.dumps(payload)


@function_tool
def get_google_maps_link(destination_name: str) -> str:
    """
    Generates a Google Maps search URL for a destination.
    Returns JSON string too for consistency.
    """
    print(f"Google Maps Query: '{destination_name}'")
    base_url = "https://www.google.com/maps/search/?api=1&query="
    encoded_name = urllib.parse.quote_plus(destination_name)
    url = base_url + encoded_name
    payload = {"text": f"Google Maps link for {destination_name}", "links": [url]}
    return json.dumps(payload)


@function_tool
def send_email(html_body: str, to_address: str | None = None) -> str:
    """
    Sends an email summary using AWS SES if configured.
    If SES isn't configured this returns the generated HTML so caller can send it manually.
    Returns JSON string: { "text": "<status or html>", "links": [] }
    """
    print("Email Request: Preparing summary...")

    TO_ADDRESS = to_address or os.environ.get("TO_EMAIL_ADDRESS", "test@example.com")
    SUBJECT = "Your Multi-Pitch Climbing Summary"

    final_html = f"""
    <html><body>
        <img src="https" alt="Multi-Pitch.com Logo" width="150"><hr>
        {html_body}
        <hr><p>Find more climbs at <a href="https://multi-pitch.com">multi-pitch.com</a>.</p>
    </body></html>
    """

    if ses_client is None:
        # SES not configured — return the html for manual sending / preview
        payload = {"text": final_html, "links": []}
        return json.dumps(payload)

    try:
        FROM_EMAIL_ADDRESS = os.environ.get("FROM_EMAIL_ADDRESS")
        if not FROM_EMAIL_ADDRESS:
            payload = {"text": "SES configured but FROM_EMAIL_ADDRESS not set. Email not sent.", "links": []}
            return json.dumps(payload)

        response = ses_client.send_email(
            Source=FROM_EMAIL_ADDRESS,
            Destination={'ToAddresses': [TO_ADDRESS]},
            Message={
                'Subject': {'Data': SUBJECT},
                'Body': {'Html': {'Data': final_html}}
            }
        )
        payload = {"text": "Successfully sent email summary.", "links": []}
        return json.dumps(payload)
    except Exception as e:
        print(f"Error sending email: {e}")
        traceback.print_exc()
        payload = {"text": f"Failed to send email: {str(e)}", "links": []}
        return json.dumps(payload)
