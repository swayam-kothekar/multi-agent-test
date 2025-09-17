# crew.py
from crewai import Crew
from agents.agents import SearcherAgent, ExtractorAgent, SummarizerAgent, PredictorAgent, DeciderAgent
from agents.tasks import news_task

# Single Crew orchestrating the agents
crew = Crew(
    agents=[
        SearcherAgent,
        ExtractorAgent,
        SummarizerAgent,
        PredictorAgent,
        DeciderAgent
    ],
    tasks=[news_task]
)
