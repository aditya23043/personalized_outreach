"""Personalised outreach pipeline: prospect -> signals -> best hook -> draft.

Free stack: DuckDuckGo search (ddgs) + any OpenAI-compatible free LLM
(Groq / Gemini free tier / local Ollama).

Usage:
  python pipeline.py --name "Jane Doe" --company "Acme Corp" --title "VP Sales" \
      --offer "an AI tool that cuts SDR research time" --provider groq
"""
import argparse
import json
import os
import re
import time
from pathlib import Path

from ddgs import DDGS
from openai import OpenAI
from pydantic import BaseModel, Field, ValidationError

# provider -> (base_url, api key env var, default model)
PROVIDERS = {
    "groq": ("https://api.groq.com/openai/v1", "GROQ_API_KEY", "llama-3.3-70b-versatile"),
    "gemini": ("https://generativelanguage.googleapis.com/v1beta/openai/", "GEMINI_API_KEY", "gemini-2.5-flash"),
    "ollama": ("http://localhost:11434/v1", None, "llama3.1:8b"),
    # Free models carry a ":free" suffix. Browse openrouter.ai/models and filter by
    # "free"; set LLM_MODEL to override if this one is retired or rate-limited.
    "openrouter": ("https://openrouter.ai/api/v1", "OPENROUTER_API_KEY", "nvidia/nemotron-3.5-lightning:free"),
}


# ---------- schemas ----------
class Signal(BaseModel):
    title: str
    snippet: str
    url: str
    date: str = ""
    source: str = ""  # linkedin | company_news | job_postings | funding | exec_interview | press


class Score(BaseModel):
    index: int
    recency: int = Field(ge=1, le=5)
    specificity: int = Field(ge=1, le=5)
    relevance: int = Field(ge=1, le=5)  # to this person's role AND the offer
    reason: str


class ScoreList(BaseModel):
    scores: list[Score]


class Draft(BaseModel):
    subject: str
    body: str


# ---------- LLM helper ----------
def get_client(provider: str) -> tuple[OpenAI, str]:
    base_url, key_env, model = PROVIDERS[provider]
    key = os.environ.get(key_env, "") if key_env else "ollama"
    if key_env and not key:
        raise SystemExit(f"Set {key_env} in your environment first.")
    return OpenAI(base_url=base_url, api_key=key), os.environ.get("LLM_MODEL", model)


def llm_json(client, model, system, user, schema, retries=2):
    """Call the LLM, expect JSON, validate with Pydantic, retry on bad output."""
    msg = user
    for _ in range(retries + 1):
        resp = client.chat.completions.create(
            model=model,
            temperature=0.3,
            messages=[
                {"role": "system", "content": system + "\nRespond with valid JSON only, no prose, no code fences."},
                {"role": "user", "content": msg},
            ],
        )
        text = resp.choices[0].message.content.strip()
        text = re.sub(r"^```(?:json)?|```$", "", text, flags=re.M).strip()
        try:
            return schema.model_validate_json(text)
        except ValidationError as e:
            msg = f"{user}\n\nYour previous output was invalid: {e}\nReturn corrected JSON."
    raise RuntimeError("LLM failed to return valid JSON")


# ---------- stage 1: signal gathering ----------
# source type -> (search kind, query templates)
# "news" hits the news index (has dates); "text" hits the general web index.
SOURCES = {
    "linkedin": ("text", [
        'site:linkedin.com/posts "{name}"',
        'site:linkedin.com/in "{name}" "{company}"',
    ]),
    "company_news": ("news", [
        '"{company}" announces OR launches OR partnership',
    ]),
    "job_postings": ("text", [
        '"{company}" hiring {title}',
        '"{company}" jobs site:boards.greenhouse.io OR site:jobs.lever.co OR site:jobs.ashbyhq.com',
    ]),
    "funding": ("news", [
        '"{company}" raises OR funding OR "Series A" OR "Series B"',
    ]),
    "exec_interview": ("text", [
        '"{name}" "{company}" interview OR podcast OR keynote',
    ]),
    "press": ("news", [
        '"{company}" "{name}"',
    ]),
}


def gather_signals(name, company, title="", per_query=10, pause=1.0) -> list[Signal]:
    seen, signals = set(), []
    with DDGS() as ddgs:
        for source, (kind, templates) in SOURCES.items():
            for template in templates:
                q = template.format(name=name, company=company, title=title or "")
                try:
                    if kind == "news":
                        results = ddgs.news(q, max_results=per_query)
                    else:
                        results = ddgs.text(q, max_results=per_query, timelimit="y")
                except Exception:
                    results = []
                for r in results:
                    url = r.get("url") or r.get("href", "")
                    if not url or url in seen:
                        continue
                    seen.add(url)
                    signals.append(Signal(
                        title=r.get("title", ""),
                        snippet=r.get("body", ""),
                        url=url,
                        date=str(r.get("date", ""))[:10],
                        source=source,
                    ))
                time.sleep(pause)  # be gentle; DDG rate-limits aggressive callers
    return signals


# ---------- stage 2: scoring ----------
def score_signals(client, model, signals, name, title, company, offer):
    listing = "\n".join(
        f"[{i}] <{s.source}> ({s.date or 'undated'}) {s.title} - {s.snippet}"
        for i, s in enumerate(signals)
    )
    system = (
        "You are an SDR research analyst. Score each signal 1-5 on: "
        "recency (5 = last 30 days), specificity (concrete fact vs vague), "
        "relevance (how naturally it connects to this person's role and our offer). "
        "Each signal is tagged with its source type. Guidance: the prospect's own LinkedIn posts "
        "and interviews are strongest (their own words); funding and job postings imply concrete "
        "initiatives (e.g. hiring SDRs = scaling outbound); generic press is weakest. "
        "Penalise signals that are not clearly about this company or person. "
        "Return {\"scores\": [{\"index\", \"recency\", \"specificity\", \"relevance\", \"reason\"}]}."
    )
    user = f"Prospect: {name}, {title} at {company}\nOur offer: {offer}\n\nSignals:\n{listing}"
    result = llm_json(client, model, system, user, ScoreList)
    valid = [s for s in result.scores if 0 <= s.index < len(signals)]
    best = max(valid, key=lambda s: s.recency + s.specificity + 2 * s.relevance)
    return best, valid


# ---------- stage 3: draft ----------
def write_draft(client, model, signal, why, name, title, company, offer, sender):
    system = (
        "You write cold outreach emails that get replies. Rules: under 100 words, "
        "open with the specific hook (not a generic greeting line), one sentence linking it "
        "to the prospect's role, one soft call to action. No flattery, no buzzwords, "
        "never invent facts beyond the hook provided. "
        "Return {\"subject\": str, \"body\": str}."
    )
    user = (
        f"Prospect: {name}, {title} at {company}\nSender: {sender}\nOffer: {offer}\n"
        f"Hook: {signal.title} - {signal.snippet} (source date {signal.date})\n"
        f"Why this hook: {why}"
    )
    return llm_json(client, model, system, user, Draft)


# ---------- orchestration ----------
def run(args):
    client, model = get_client(args.provider)

    print("1/3 Gathering signals...")
    signals = gather_signals(args.name, args.company, args.title)
    if not signals:
        raise SystemExit("No signals found. (Edge-case handling comes later.)")
    print(f"    found {len(signals)} signals")

    print("2/3 Scoring signals...")
    best, scores = score_signals(client, model, signals, args.name, args.title, args.company, args.offer)
    hook = signals[best.index]

    print("3/3 Drafting...")
    draft = write_draft(client, model, hook, best.reason, args.name, args.title,
                        args.company, args.offer, args.sender)

    report = (
        f"# Outreach draft: {args.name} ({args.company})\n\n"
        f"**Subject:** {draft.subject}\n\n{draft.body}\n\n---\n"
        f"**Hook ({hook.source}):** {hook.title}\n**Source:** {hook.url} ({hook.date})\n"
        f"**Why this hook:** {best.reason}\n"
        f"**Scores:** recency {best.recency}, specificity {best.specificity}, relevance {best.relevance}\n"
        f"\n_Draft only. Review before sending._\n"
    )
    out_dir = Path("out")
    out_dir.mkdir(exist_ok=True)
    out_file = out_dir / f"{args.name.replace(' ', '_').lower()}.md"
    out_file.write_text(report)
    print("\n" + report)
    print(f"Saved to {out_file}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--company", required=True)
    p.add_argument("--title", default="")
    p.add_argument("--offer", default="our product")
    p.add_argument("--sender", default="the sales team")
    p.add_argument("--provider", choices=PROVIDERS, default="groq")
    run(p.parse_args())
