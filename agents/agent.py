# agents/agents.py
from crewai import Agent

# Searcher: fetches finance news via Serper (returns raw results)
SearcherAgent = Agent(
    role="Searcher",
    goal="Given a finance query, search the web (news) and return raw article snippets & urls.",
    backstory="Use Serper/google search. Return up to N results with title, snippet, url, published_date.",
    verbose=False
)

# Extractor: parses and extracts structured info: date, company tickers, sentiment hints, numeric events
ExtractorAgent = Agent(
    role="Extractor",
    goal="From raw news text, extract structured fields: headline, date, tickers mentioned, numeric facts, short excerpt.",
    backstory="Be conservative and precise. Provide JSON list of extracted items.",
    verbose=False
)

# Summarizer: condenses extracted news into short summaries and rough sentiment
SummarizerAgent = Agent(
    role="Summarizer",
    goal="Summarize extracted items into concise bullets and compute simple sentiment/impact scores.",
    backstory="Return summary and a numeric sentiment (-1..1) and confidence.",
    verbose=False
)

# Predictor: given summarized news features, compute simple predictive features (could be ML)
PredictorAgent = Agent(
    role="Predictor",
    goal="Transform summaries into features and produce a short prediction stub (no final text).",
    backstory="You can use simple heuristics or ML models. Output structured features for the Decider.",
    verbose=False
)

# Decider: accepts predictor + summarizer outputs, composes final text via OpenAI (final call)
DeciderAgent = Agent(
    role="Decider",
    goal="Decide final output: a human-readable answer and a confidence score. This agent will call OpenAI to produce final explanation/prediction using the provided features; it should be the only agent that calls OpenAI for final user-facing text.",
    backstory="Aggregate inputs, weigh them, and call the designated low-cost OpenAI model to produce final output.",
    verbose=True
)
