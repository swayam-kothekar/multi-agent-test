# agents/tasks.py
from crewai import Task

news_task = Task(
    description="Given a finance query (company name / ticker / sector), fetch live news, extract facts, summarize, predict, and output a decision.",
    expected_output="A final text answer (prediction/explanation) and JSON with sources & confidence."
)
