from services.llm import chat_json


def extract_signals(prospect: dict, research: list[dict]) -> list[dict]:
    result = chat_json(
        """You are a careful B2B research analyst. Extract only factual, prospect-relevant signals
from the supplied public search results. Never infer personal facts. Every signal must include
headline, description, why_it_matters, date (ISO date or null), evidence_quote, url, confidence
(high/medium/low). The URL must be copied from the source that supports the signal. If evidence
is weak or unrelated, omit it. Return JSON: {\"signals\": [...]}.""",
        {"prospect": prospect, "sources": research},
    )
    return result.get("signals", [])
