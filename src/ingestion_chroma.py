import os
import glob
import json
from pathlib import Path
from datetime import datetime
import shutil

# LangChain Imports
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders.recursive_url_loader import RecursiveUrlLoader
from bs4 import BeautifulSoup
from langchain_openai import OpenAIEmbeddings 
from agents import function_tool
from dotenv import load_dotenv
import asyncio

load_dotenv()


openai_api_key = os.environ.get("OPENAI_API_KEY")

# --- Clients ---
# ses_client = boto3.client('ses')
# FROM_EMAIL_ADDRESS = os.environ.get('FROM_EMAIL_ADDRESS')

# --- RAG Setup: Initialize Chroma DB with OpenAIEmbeddings ---
vectorstore = None
if not openai_api_key:
    print("Warning: OPENAI_API_KEY not found. RAG will fail.")
    raise ValueError("OPENAI_API_KEY is required for OpenAIEmbeddings")

print("Initializing Chroma Vector Store with OpenAIEmbeddings...")

# --- Configuration ---
CHROMA_PATH = "chroma_db"
DATA_DIR = "data"
SITE_URL = "https://multi-pitch.com/"

# Use OpenAIEmbeddings embeddings for local testing    
EMBEDDING_MODEL_NAME = "text-embedding-3-small" 

EMBEDDING_MODEL = OpenAIEmbeddings(
    model=EMBEDDING_MODEL_NAME, 
    openai_api_key=openai_api_key
)

# --- Utility Functions ---

def create_climb_documents(climbs_json_path, weather_json_path):
    """
    Loads, merges, and formats structured JSON data into LangChain Document objects.
    This creates a single, comprehensive text string (the 'narrative') for each climb.
    """
    if not EMBEDDING_MODEL:
        print("Cannot create documents: Embedding model not initialized.")
        return []

    print(f"Loading structured data from {climbs_json_path} and {weather_json_path}...")
    
    # 1. Load Data
    with open(climbs_json_path, 'r') as f:
        climb_data = json.load(f)['climbs']
    
    with open(weather_json_path, 'r') as f:
        weather_data = json.load(f)
        # Convert weather_data list to a dictionary keyed by climbId for easy lookup
        weather_map = {item['climbId']: item for item in weather_data}
        
    documents = []

    # 2. Merge and Create Document Narrative
    for climb in climb_data:
        climb_id = climb.get('id')
        weather = weather_map.get(climb_id, {})
        
        # --- Create a comprehensive weather summary (simplified) ---
        weather_summary = "Weather information not available."
        if weather and 'currently' in weather:
            # We'll summarize the next 3 days (offsetPlus1 to offsetPlus3)
            forecasts = []
            for i in range(1, 4):
                offset_key = f"offsetPlus{i}"
                if offset_key in weather:
                    day_data = weather[offset_key]
                    date = datetime.fromtimestamp(day_data['time']).strftime('%A, %B %d')
                    desc = day_data['description']
                    temp = day_data['temperatureHigh']
                    precip = day_data['precipProbability']
                    forecasts.append(
                        f"On {date}: {desc} (High {temp:.1f}°C, Rain chance: {precip*100:.0f}%)"
                    )
            
            if forecasts:
                weather_summary = "7-Day Forecast Highlights:\n" + "\n".join(forecasts)
        
        # --- Create the main RAG text narrative ---
        # The narrative must include ALL relevant attributes for semantic search
        narrative = f"""
        Climbing Route Knowledge:
        ID: {climb_id}
        Route Name: {climb.get('routeName')}
        Cliff: {climb.get('cliff')}
        Location: {climb.get('')}, {climb.get('country')}
        Length: {climb.get('length')}m, Pitches: {climb.get('pitches')}
        Trad Grade: {climb.get('tradGrade')} {climb.get('techGrade')} ({climb.get('gradeSys')})
        Approach Time: {climb.get('approachTime')} minutes, Difficulty: {climb.get('approachDifficulty')}
        Tidal Route: {'Yes' if climb.get('tidal') else 'No'}
        Abseil Required: {'Yes' if climb.get('abseil') else 'No'}
        
        {weather_summary}
        """
        
        # 3. Package as LangChain Document
        document = Document(
            page_content=narrative.strip(),
            metadata={
                "source": "climb_data.json",
                "climb_id": climb_id,
                "location": f"{climb.get('county')}, {climb.get('country')}",
                "grade": climb.get('originalGrade')
            }
        )
        print(f"Successfully created document {document}")
        documents.append(document)
        
    print(f"Successfully created {len(documents)} climb documents.")
    return documents

def create_compendium_documents(data_dir):
    """
    Loads and chunks all .md files (compendium and training) from the data directory.
    """
    print(f"Loading Markdown documents from {data_dir}...")
    loader = DirectoryLoader(data_dir, glob="**/*.md", loader_cls=TextLoader, recursive=True)
    raw_documents = loader.load()
    
    if not raw_documents:
        print("No Markdown files found.")
        return []
        
    # Text Splitter configuration
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=4000, # Large chunks for comprehensive technical context
        chunk_overlap=400,
        length_function=len,
        separators=["\n\n\n", "\n\n", "\n", " ", ""]
    )
    
    compendium_documents = text_splitter.split_documents(raw_documents)
    
    # Add a specific metadata tag for compendium documents
    for doc in compendium_documents:
        doc.metadata['source_type'] = 'compendium_knowledge'
        
    print(f"Successfully split compendium/training files into {len(compendium_documents)} chunks.")
    return compendium_documents

def bs_extractor(html: str) -> str:
    """
    Custom extractor function for BeautifulSoup.
    It attempts to strip out navigation, footers, and other noise
    by targeting common semantic HTML tags like 'main', 'article', 'section'.
    """
    soup = BeautifulSoup(html, "lxml")
    
    # Try to find the main content, fall back to body
    main_content = (
        soup.find("main") or 
        soup.find("article") or 
        soup.find("div", class_=["content", "main", "post-body"]) or 
        soup.body
    )
    
    if not main_content:
        return ""

    # Remove common noise elements
    for tag in main_content(["nav", "footer", "header", "aside", "script", "style"]):
        tag.decompose()
        
    # Get text, strip whitespace, and join paragraphs
    text = main_content.get_text(separator="\n", strip=True)
    return text


def create_website_documents(url: str) -> list[Document]:
    """
    Loads and chunks all pages from the live website.
    """
    print(f"Starting website scrape of {url}...")
    
    try:
        # Use RecursiveUrlLoader to crawl the site
        # max_depth=10 means it will follow links 10 levels deep from the root.
        # Adjust max_depth as needed.
        loader = RecursiveUrlLoader(
            url=url, 
            max_depth=10, 
            extractor=bs_extractor,
            prevent_outside=True, # Stay on the multi-pitch.com domain
            use_async=True, # Faster parallel scraping
            timeout=10,
            check_response_status=True,
            # Exclude common noise/binary files
            exclude_dirs=[
                "https://multi-pitch.com/img/", 
                "https://multi-pitch.com/css/",
                "https://multi-pitch.com/js/"
            ]
        )
        
        web_docs_raw = loader.load()
        
        if not web_docs_raw:
            print("No documents found from website scrape.")
            return []
            
        print(f"Scraped {len(web_docs_raw)} pages. Now splitting...")

        # Split the scraped text
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1500, # Smaller chunks for web text
            chunk_overlap=200,
            length_function=len,
            separators=["\n\n", "\n", ". ", " ", ""]
        )
        
        website_documents = text_splitter.split_documents(web_docs_raw)
        
        # Add a specific metadata tag for website documents
        for doc in website_documents:
            doc.metadata['source_type'] = 'website'
            
        print(f"Successfully split website content into {len(website_documents)} chunks.")
        return website_documents

    except Exception as e:
        print(f"Error during website scrape: {e}")
        return []


def ingest_data_to_chroma():
    """Main function to run the full ingestion process."""
    if not EMBEDDING_MODEL:
        print("Ingestion failed: Embedding model not available.")
        return

    climbs_path = Path(DATA_DIR) / "climbs.json"
    weather_path = Path(DATA_DIR) / "weather.json"
    
    # 1. Prepare Documents from all sources
    print("--- Starting Data Ingestion ---")
    climb_docs = create_climb_documents(climbs_path, weather_path)
    compendium_docs = create_compendium_documents(DATA_DIR)
    website_docs = create_website_documents(SITE_URL)
    
    all_documents = climb_docs + compendium_docs + website_docs
    # all_documents = climb_docs 
    
    if not all_documents:
        print("No documents to ingest. Check data files and website.")
        return

    # 2. Instantiate Chroma DB and Ingest
    print(f"Total documents to ingest: {len(all_documents)}")
    
    # Delete previous Chroma instance if it exists (for fresh ingest)
    if os.path.exists(CHROMA_PATH):
        import shutil
        shutil.rmtree(CHROMA_PATH)
        print(f"Removed existing Chroma directory at {CHROMA_PATH}.")

    print(f"Starting ingestion into Chroma at '{CHROMA_PATH}'...")

    vectorstore = Chroma.from_documents(
        documents=all_documents,
        embedding=EMBEDDING_MODEL,
        persist_directory=CHROMA_PATH
    )
    collection = vectorstore._collection
    count = collection.count()

    sample_embedding = collection.get(limit=1, include=["embeddings"])["embeddings"][0]
    dimensions = len(sample_embedding)
    print(f"There are {count:,} vectors with {dimensions:,} dimensions in the vector store")
    print("Ingestion complete. Chroma DB saved to disk.")

if __name__ == "__main__":
    # Ensure this script is run from the project root directory where 'data/' exists
    ingest_data_to_chroma()

