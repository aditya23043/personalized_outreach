# GTM Outreach Assistant

A Python + Streamlit implementation of PS-3 (GTM): research a prospect, extract public signals,
score evidence, and produce an outreach draft for human review. It never sends email.

## Stack
- Streamlit UI
- Tavily Search API
- OpenAI-compatible Chat Completions API (OpenAI or compatible provider)
- Deterministic Python signal scoring
- SQLite run history

## Setup

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env
```

Add your API keys to `.env`, then run:

```bash
streamlit run app.py
```

`LLM_BASE_URL` and `LLM_MODEL` let you select an OpenAI-compatible provider/model.
The default is OpenAI's API. Ensure the selected model supports JSON response format.

## Pipeline
1. Search indexed public sources for the person and company.
2. Ask the LLM to extract attributable signals with dates and URLs.
3. Score each signal in Python (relevance 40, recency 30, evidence quality 30).
4. Generate a draft using only sufficiently scored, sourced signals.
5. A human edits and approves/rejects. Approval is stored; nothing is sent.

## Important limitations / next improvements
- Search results are evidence candidates, not verified truth. Open the sources before sending.
- LinkedIn may restrict automated access; this app does not bypass login or access controls.
- Current extraction trusts the search provider's snippets. Add a page-fetch/readability stage and
  stronger date/source validation before treating this as production software.
- The scoring rubric is intentionally simple and explainable; tune it against test cases.
- Add tests for no-results, stale signals, conflicting claims and irrelevant company news.
- Never send outreach without explicit human approval and applicable privacy/compliance checks.
