# utils.py
import os
from dotenv import load_dotenv
load_dotenv()
from langchain_community.utilities import GoogleSerperAPIWrapper

SERPER_API_KEY = os.getenv("SERPER_API_KEY")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-3.5-turbo")
MAX_SEARCH_RESULTS = int(os.getenv("MAX_SEARCH_RESULTS", "8"))

# Initialize Serper wrapper (langchain community)
def serper_search(query, num_results=MAX_SEARCH_RESULTS):
    """
    Returns a list of search results (dicts) from Serper / LangChain wrapper.
    Each item: {title, snippet, link, published}
    """
    # The LangChain wrapper uses env var SERPER_API_KEY
    search = GoogleSerperAPIWrapper()
    # It returns a combined text. For a simple pipeline, call search.results or text
    text = search.run(query)
    # For robust parsing you'd use the wrapper's structured outputs; for now we return the raw text blob
    return {"raw": text}
