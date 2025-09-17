# main.py
import os
import json
from dotenv import load_dotenv
load_dotenv()

from utils import serper_search, OPENAI_MODEL
from predictor import simple_feature_builder, trivial_predictor

# We'll simulate the multi-agent pipeline sequentially here for simplicity.
# In a production CrewAI setup, each "Agent" could be run via crew.kickoff and pass messages.

from openai import OpenAI

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

OUTPUT_DIR = "output"
os.makedirs(OUTPUT_DIR, exist_ok=True)

def run_pipeline(query):
    # 1) Search (SearcherAgent)
    print("[Searcher] Running Serper search...")
    search_results = serper_search(f"{query} finance news")  # wraps Serper/langchain
    raw_text = search_results.get("raw", "")

    # 2) Extract (ExtractorAgent) - naive extraction
    print("[Extractor] Extracting headlines and simple metadata...")
    # For demo: split by lines, create fake items (replace with proper parsing)
    items = []
    lines = raw_text.splitlines()
    for i, line in enumerate(lines[:8]):
        items.append({"headline": line.strip()[:200], "url": "", "published": None, "excerpt": line.strip(), "days_ago": i})

    # 3) Summarize + sentiment (SummarizerAgent) - use OpenAI-lite or local heuristics
    print("[Summarizer] Summarizing and scoring sentiment heuristically...")
    # Extremely lightweight sentiment: keyword-based
    summaries = []
    neg_words = {"drop","fall","decline","loss","cut","downgrade","slump"}
    pos_words = {"rise","gain","up","beat","surge","upgrade","profit"}
    for it in items:
        text = it["excerpt"].lower()
        pos = sum(1 for w in pos_words if w in text)
        neg = sum(1 for w in neg_words if w in text)
        sentiment = (pos - neg) / max(1, (pos + neg + 1))
        summaries.append({"headline": it["headline"], "sentiment": sentiment, "days_ago": it["days_ago"]})

    # 4) PredictorAgent: features + heuristic predict
    print("[Predictor] Building features & making heuristic prediction...")
    features = simple_feature_builder(summaries)
    pred = trivial_predictor(features)

    # 5) DeciderAgent: Use OpenAI to produce final explainable output (ONLY final OpenAI call)
    print("[Decider] Calling OpenAI for final answer (model: {})...".format(OPENAI_MODEL))
    prompt = f"""
You are a financial assistant. Given the following query: "{query}"
You have these summarized news bullets (headline + sentiment):
{json.dumps(summaries, indent=2)}

Computed features:
{json.dumps(features, indent=2)}

Heuristic prediction (direction & score):
{json.dumps(pred, indent=2)}

Produce a compact final answer with:
1) short prediction (UP / DOWN / FLAT),
2) confidence (0-100%),
3) 3-sentence human-friendly explanation that references the top 2 headlines by sentiment,
4) list of up to 5 source snippets (headline + first 120 chars).

Be concise and label sections.

Return JSON with keys: final_text, direction, confidence, sources.
"""

    resp = client.chat.completions.create(model=OPENAI_MODEL,
    messages=[{"role":"system","content":"You are a concise financial assistant."},
              {"role":"user","content":prompt}],
    max_tokens=300,
    temperature=0.2)

    final_text = resp.choices[0].message.content.strip()

    out = {
        "query": query,
        "summaries": summaries,
        "features": features,
        "heuristic_prediction": pred,
        "final_output": final_text,
    }

    # Save
    out_path = os.path.join(OUTPUT_DIR, "result.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    return out

if __name__ == "__main__":
    q = input("Enter finance query (company / ticker / sector): ").strip()
    result = run_pipeline(q)
    print("\n=== Final Output ===\n")
    print(result["final_output"])
