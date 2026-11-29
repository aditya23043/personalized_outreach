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
    "openrouter": ("https://openrouter.ai/api/v1", "OPENROUTER_API_KEY", "nvidia/nemotron-3-ultra-550b-a55b:free"),
}


# ---------- schemas ----------
class Signal(BaseModel):
    title: str
    snippet: str
    url: str
    date: str = ""
    source: str = ""  # linkedin | company_news | job_postings | funding | exec_interview | press
    scope: str = ""   # "person" (about the prospect) or "company" (about their employer)


class Score(BaseModel):
    index: int
    recency: int = Field(ge=1, le=5)
    specificity: int = Field(ge=1, le=5)
    relevance: int = Field(ge=1, le=5)  # to this person's role AND the offer
    reason: str


class ScoreList(BaseModel):
    scores: list[Score]


class Draft(BaseModel):
    angle: str  # reasoning for the human reviewer: their likely problem + bridge to the offer
    subject: str
    body: str


# ---------- LLM helper ----------
def get_client(provider: str) -> tuple[OpenAI, str]:
    base_url, key_env, model = PROVIDERS[provider]
    key = os.environ.get(key_env, "") if key_env else "ollama"
    if key_env and not key:
        raise SystemExit(f"Set {key_env} in your environment first.")
    return OpenAI(base_url=base_url, api_key=key), os.environ.get("LLM_MODEL", model)


def llm_json(client, model, system, user, schema, retries=3, max_tokens=3000):
    """Call the LLM, expect JSON, validate with Pydantic, retry on empty or bad output."""
    msg = user
    last_problem = "unknown"
    for attempt in range(retries + 1):
        resp = client.chat.completions.create(
            model=model,
            temperature=0.3,
            max_tokens=max_tokens,  # headroom so reasoning models don't run out before answering
            messages=[
                {"role": "system", "content": system + "\nRespond with valid JSON only, no prose, no code fences."},
                {"role": "user", "content": msg},
            ],
        )
        # Providers (esp. free tiers) sometimes return no choices or empty content.
        if not resp.choices:
            last_problem = f"no choices returned ({getattr(resp, 'error', None)})"
        else:
            choice = resp.choices[0]
            text = (choice.message.content or "").strip()
            if text:
                text = re.sub(r"^```(?:json)?|```$", "", text, flags=re.M).strip()
                try:
                    return schema.model_validate_json(text)
                except ValidationError as e:
                    last_problem = f"invalid JSON: {e}"
                    msg = f"{user}\n\nYour previous output was invalid: {e}\nReturn corrected JSON."
            else:
                last_problem = f"empty content (finish_reason={choice.finish_reason})"
        print(f"    ! LLM attempt {attempt + 1}/{retries + 1} failed: {last_problem}")
        time.sleep(1 + attempt)
    raise RuntimeError(f"LLM failed after {retries + 1} attempts. Last problem: {last_problem}")


# ---------- stage 1: signal gathering ----------
# source type -> (scope, search kind, query templates)
# Queries are deliberately simple: DuckDuckGo handles long OR-chains and stacked
# quotes poorly and returns nothing. Person-scope sources can legitimately be empty
# for newer people; company-scope sources are the fallback.
SOURCES = {
    "linkedin": ("person", "text", [
        '"{name}" {company} linkedin',
        'site:linkedin.com/posts "{name}"',
    ]),
    "exec_interview": ("person", "text", ['"{name}" {company} interview podcast']),
    "press": ("person", "news", ['"{name}" {company}']),
    "company_news": ("company", "news", ["{company} news", "{company} announces"]),
    "funding": ("company", "news", ["{company} funding"]),
    "job_postings": ("company", "text", ["{company} hiring {title}", "{company} careers jobs"]),
}


def _search(ddgs, kind, query, n, retries=1):
    """Run one search. Retries on errors; reports failures instead of hiding them."""
    fn = ddgs.news if kind == "news" else ddgs.text
    for attempt in range(retries + 1):
        try:
            return fn(query, max_results=n)
        except Exception as e:
            msg = f"{type(e).__name__}: {e}"
            if "no results" in msg.lower():  # a genuinely empty result, not a failure
                return []
            if attempt < retries:
                time.sleep(2 * (attempt + 1))
                continue
            print(f"    ! search failed for {query!r}: {msg}")
    return []


def gather_signals(name, company, title="", per_query=4, pause=1.0) -> list[Signal]:
    seen, signals, counts = set(), [], {}
    with DDGS() as ddgs:
        for source, (scope, kind, templates) in SOURCES.items():
            counts[source] = 0
            for template in templates:
                q = " ".join(template.format(name=name, company=company, title=title).split())
                for r in _search(ddgs, kind, q, per_query):
                    url = r.get("url") or r.get("href", "")
                    if not url or url in seen:
                        continue
                    seen.add(url)
                    counts[source] += 1
                    signals.append(Signal(
                        title=r.get("title", ""),
                        snippet=r.get("body", ""),
                        url=url,
                        date=str(r.get("date", ""))[:10],
                        source=source,
                        scope=scope,
                    ))
                time.sleep(pause)  # be gentle; DDG rate-limits aggressive callers
    print("    per source: " + ", ".join(f"{k}={v}" for k, v in counts.items()))
    n_person = sum(1 for s in signals if s.scope == "person")
    if signals and n_person == 0:
        print("    note: nothing found about the person; falling back to company-level signals")
    return signals


# ---------- stage 2: scoring ----------
def score_signals(client, model, signals, name, title, company, offer):
    listing = "\n".join(
        f"[{i}] <{s.source}/{s.scope}> ({s.date or 'undated'}) {s.title} - {s.snippet}"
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
        "Scope: person = about the prospect, company = about their employer. Prefer person-scope "
        "when comparably good, but a strong recent company signal beats a weak or off-target "
        "person signal. A LinkedIn profile snippet is useful for role context, not a hook by itself. "
        "Return {\"scores\": [{\"index\", \"recency\", \"specificity\", \"relevance\", \"reason\"}]}."
    )
    user = f"Prospect: {name}, {title} at {company}\nOur offer: {offer}\n\nSignals:\n{listing}"
    result = llm_json(client, model, system, user, ScoreList)
    valid = [s for s in result.scores if 0 <= s.index < len(signals)]
    best = max(valid, key=lambda s: s.recency + s.specificity + 2 * s.relevance)
    return best, valid


# ---------- stage 3: draft ----------
DRAFT_SYSTEM = """You write first-touch cold emails from a sales rep to ONE specific person.
The email must feel written TO them, not ABOUT them.

Work in this order. Fill `angle` first; it is shown to the human reviewer:
1. What does this hook mean for this person's day-to-day priorities in their role?
   State one plausible problem or goal they have because of it.
2. What is the honest, specific bridge from that problem to our offer? If the fit is
   weak, keep the bridge tentative and curious. Never claim the offer solves something
   it plainly does not.

Email rules:
- Speak directly to them ("you", "your team"). Never describe them in the third person
  and never restate the headline back to them.
- Reference the hook in at most one short clause, as a shared observation, not a news report.
- Spend the rest on their likely problem, then a one-line bridge to the offer.
- Under 90 words. End with ONE question about THEIR situation (not "do you have 5 minutes?").
- No flattery, no buzzwords, no facts beyond what the hook states. Do not dramatise bad news.
- If the hook scope is "company", you know nothing about what this person personally did.
  Anchor on the company event and what it likely means for someone in their role. Do not
  imply you have followed their work.

Contrast (different topic, to show the style):
BAD:  "Acme raised a $20M Series B. Our tool saves reps time. Want a demo?"
GOOD: "Saw Acme's Series B. Going from 5 to 15 reps usually turns ramp time into the
       bottleneck. How are you onboarding the new SDRs right now?"

Return {"angle": str, "subject": str, "body": str}."""


def write_draft(client, model, signal, why, name, title, company, offer, sender):
    user = (
        f"Prospect: {name}, {title} at {company}\nSender: {sender}\nOffer: {offer}\n"
        f"Hook ({signal.source}, scope={signal.scope}): {signal.title} - {signal.snippet} (source date {signal.date})\n"
        f"Why this hook was chosen: {why}"
    )
    return llm_json(client, model, DRAFT_SYSTEM, user, Draft)


# ---------- orchestration ----------
def run(args):
    client, model = get_client(args.provider)

    print("1/3 Gathering signals...")
    signals = gather_signals(args.name, args.company, args.title)
    if not signals:
        raise SystemExit("No signals found. If the log above shows search failures, you were likely "
                         "rate-limited: wait a minute and retry, or raise `pause` in gather_signals.")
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
        f"**Angle (reasoning):** {draft.angle}\n"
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
