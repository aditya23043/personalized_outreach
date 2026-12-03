from datetime import date, datetime


def score_signals(signals: list[dict]) -> list[dict]:
    """Transparent deterministic scoring: relevance 0-40, recency 0-30, evidence 0-30."""
    scored = []
    today = date.today()
    for signal in signals:
        relevance = 0
        text = " ".join(str(signal.get(k, "")) for k in ("why_it_matters", "description")).lower()
        if any(word in text for word in ("role", "team", "engineering", "sales", "growth", "strategy", "product")):
            relevance += 20
        if signal.get("why_it_matters"):
            relevance += 20

        recency = 10
        raw_date = signal.get("date")
        if raw_date:
            try:
                d = datetime.fromisoformat(raw_date[:10]).date()
                age = (today - d).days
                recency = 30 if age <= 30 else 22 if age <= 90 else 12 if age <= 365 else 5
            except (ValueError, TypeError):
                recency = 5

        confidence = str(signal.get("confidence", "low")).lower()
        evidence = 30 if confidence == "high" else 20 if confidence == "medium" else 8
        if not signal.get("url") or not signal.get("evidence_quote"):
            evidence = min(evidence, 5)

        signal["score"] = relevance + recency + evidence
        signal["score_reason"] = f"Relevance {relevance}/40 · Recency {recency}/30 · Evidence {evidence}/30"
        scored.append(signal)
    return scored
