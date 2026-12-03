from services.llm import chat_json


def write_outreach(prospect: dict, signals: list[dict], offer_context: str) -> dict:
    usable = [s for s in signals if s.get("url") and s.get("score", 0) >= 35]
    result = chat_json(
        """Write a concise, natural first-touch B2B email. Use at most ONE strongest signal.
Do not fabricate facts, claim familiarity, or overstate what the source says. If no defensible
signal exists, explicitly return a cautious generic draft and say personalisation is insufficient.
Avoid flattery and generic openers. Include a clear, low-friction CTA. Return JSON with
subject, body, rationale, selected_signal_url, and personalisation_confidence.""",
        {"prospect": prospect, "eligible_signals": usable[:5], "offer_context": offer_context},
    )
    return result
