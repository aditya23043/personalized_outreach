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
    offer_fit: int = Field(ge=1, le=5)  # would THIS person care about the offer at all?
    offer_fit_reason: str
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
                    last_problem = f"invalid JSON (finish_reason={choice.finish_reason}): {str(e)[:120]}"
                    if choice.finish_reason == "length":
                        max_tokens = int(max_tokens * 1.5)  # reply was cut off: allow more room
                        msg = user
                    else:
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


# Backends are tried in order until one returns results. "No results" from one backend
# can mean blocked/throttled, not truly empty, so it never ends the search by itself.
# "auto" (let ddgs choose) is the last resort. Unknown backend names just fail and are skipped.
TEXT_BACKENDS = ["duckduckgo", "brave", "bing", "mojeek", "yahoo", "auto"]
NEWS_BACKENDS = ["duckduckgo", "bing", "yahoo", "auto"]

# Relevancy
MIN_OFFER_FIT = 3   # below this, the offer is irrelevant to this person: don't draft
MIN_RELEVANCE = 4   # below this, no signal is a strong enough hook: don't draft


def _search(kind, query, n):
    """Run one search, trying each backend with a fresh client until one returns results."""
    backends = NEWS_BACKENDS if kind == "news" else TEXT_BACKENDS
    notes = []
    for backend in backends:
        try:
            with DDGS() as ddgs:  # fresh client: avoids reusing a dead connection
                fn = ddgs.news if kind == "news" else ddgs.text
                results = fn(query, max_results=n, backend=backend)
            if results:
                return results
            notes.append(f"{backend}: empty")
        except Exception as e:
            msg = f"{type(e).__name__}: {e}"
            if "no results" in msg.lower():
                notes.append(f"{backend}: no results")
            else:
                notes.append(f"{backend}: {msg[:60]}")
        time.sleep(0.5)
    print(f"    ! nothing for {query!r} -> " + "; ".join(notes))
    return []


def gather_signals(name, company, title="", per_query=14, pause=5.5) -> list[Signal]:
    seen, signals, counts = set(), [], {}
    for source, (scope, kind, templates) in SOURCES.items():
        counts[source] = 0
        for template in templates:
            q = " ".join(template.format(name=name, company=company, title=title).split())
            for r in _search(kind, q, per_query):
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
            time.sleep(pause)  # be gentle; search engines rate-limit aggressive callers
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
        "person signal. A LinkedIn profile or post showing a recent role change or new job is a valid "
        "hook when the offer relates to starting a role. Otherwise a bare profile snippet is only "
        "role context. "
        "Keep each reason under 15 words. "
        "FIRST decide offer_fit (1-5): how plausible is it that THIS person, in their role at THIS "
        "company, would care about our offer at all, ignoring the signals? Be strict. Use 1-2 if the "
        "offer has no believable connection to their role or work (for example a consumer gadget "
        "offered to a software engineer), 3 if loosely related, 4-5 only if it clearly addresses "
        "something in their job. Never stretch to invent a connection. Then score each signal. "
        "Return {\"offer_fit\": int, \"offer_fit_reason\": str, "
        "\"scores\": [{\"index\", \"recency\", \"specificity\", \"relevance\", \"reason\"}]}."
    )
    user = f"Prospect: {name}, {title} at {company}\nOur offer: {offer}\n\nSignals:\n{listing}"
    result = llm_json(client, model, system, user, ScoreList, max_tokens=6000)
    valid = [s for s in result.scores if 0 <= s.index < len(signals)]
    strong = [s for s in valid if s.relevance >= MIN_RELEVANCE]
    best = max(strong, key=lambda s: s.recency + s.specificity + 2 * s.relevance) if strong else None
    return result, valid, best


# ---------- stage 3: draft ----------
DRAFT_SYSTEM = """You write strategic outreach emails from a sales rep to ONE specific person.
This is NOT a mass cold email. We chose this person deliberately and already have their
contact, so never explain how we got their details, never open with who we are, and never
write "I hope this finds you well". Do not imply any prior conversation or relationship that
is not stated in the input.

The reader is a busy, senior person silently asking: "Why should I talk to this person? Why
should I give even 5 minutes to this email?" Within the first two sentences the email must
show (a) we know something real about THEIR situation and (b) there is something in it for
them. If it cannot do both, it fails.

Fill `angle` first (shown to the human reviewer) with three short parts:
- Their situation: what the hook means for this person's priorities in their role.
- What is in it for them: the specific, concrete value we can offer against that.
- Why now / why us: why this is timely, and the honest basis for credibility (only from the
  sender and offer info given). If the fit between hook and offer is weak, keep the claim
  tentative and curious instead of overstating it.

Email body structure, in this order:
1. Greeting: "Hi <greeting name>," on its own line (first-name basis, using the greeting name given).
2. Opening (1-2 sentences): a specific observation about their situation drawn from the hook,
   framed as insight about THEIR world, not a news recap.
3. Main (2-3 sentences): the problem or opportunity this likely creates for them, and how our
   offer relates to it. One concrete benefit, not a feature list.
4. Close (1 sentence): ONE open-ended question about their priorities or approach that is easy
   to answer in a line and makes replying feel natural. No yes/no meeting asks, no "do you
   have 5 minutes", no calendar links.
5. Sign-off: "Best," then the sender name.

Tonality: peer to peer. Warm, direct, confident, curious; a smart colleague who did their
homework, not a salesperson. Plain words, short sentences. No hype, no flattery, no buzzwords,
no exclamation marks, no begging. Respect their time: 90-130 words in the body.

Writing style (it must read like a person typed it, not a template):
- Never use em dashes or en dashes. Use a period or a comma, or rewrite the sentence.
- No colon-led lists ("this helps with: a, b and c") and no three-item benefit lists.
  Mention at most one benefit, in a normal sentence.
- No colons or semicolons inside sentences. Use ordinary connecting words (and, so, because).
- No congratulations and no filler openers or phrases such as "exactly that", "I wanted to
  reach out", "figured it could", "touch base", "leverage", "streamline", "usually means".
- Write in first person ("I", "we"). Contractions are fine. Vary sentence length.
- Sound like you are messaging a colleague you respect, not drafting a press release.

Hard rules:
- Speak to "you" and "your team". Never restate the headline or describe them in third person.
- No invented facts, names, statistics or customer results. Use only the hook and the offer text.
- Do not dramatise bad news.
- If the hook scope is "company", you know nothing about what this person personally did.
  Anchor on the company event and what it likely means for someone in their role. Do not imply
  you have followed their work.
- Subject: under 7 words, specific to their situation, no clickbait, no "quick question".
- Do not infer extra facts about them or about how our offer works. Mention only what appears
  in the hook or the offer text.

Illustration of the style (different topic; do not copy its claims):
Subject: Ramp time for the new SDR cohort
Hi Priya,

Acme is taking the sales team from 5 to 15 reps this quarter. At that point ramp time usually
becomes the quiet bottleneck, because every new hire leans on the same two senior reps to learn
the pitch.

We help teams in that spot get new reps selling in weeks instead of months by turning their
best calls into a practical onboarding path. It keeps your top people selling instead of coaching.

How are you planning to get the new cohort up to speed?

Best,
Sam

Return {"angle": str, "subject": str, "body": str}."""


def write_draft(client, model, signal, why, name, title, company, offer, sender):
    first_name = name.split()[0]
    user = (
        f"Prospect: {name}, {title} at {company}\n"
        f"Greeting name: {first_name}\n"
        f"Sender (sign off with this): {sender}\nOffer: {offer}\n"
        f"Hook ({signal.source}, scope={signal.scope}): {signal.title} - {signal.snippet} "
        f"(source date {signal.date})\n"
        f"Why this hook was chosen: {why}"
    )
    return llm_json(client, model, DRAFT_SYSTEM, user, Draft)

def no_draft(args, verdict, reason):
    report = (
        f"# No outreach draft: {args.name} ({args.company})\n\n"
        f"**Verdict:** {verdict}\n**Reason:** {reason}\n**Offer:** {args.offer}\n\n"
        f"_No email generated. Try a different offer or prospect._\n"
    )
    out_dir = Path(args.out_dir)
    out_dir.mkdir(exist_ok=True)
    out_file = out_dir / f"{args.name.replace(' ', '_').lower()}.md"
    out_file.write_text(report)
    print("\n" + report)
    print(f"Saved to {out_file}")

# ---------- orchestration ----------
def run(args):
    client, model = get_client(args.provider)

    print("Available text backends: ", TEXT_BACKENDS)
    print("Available news backends: ", NEWS_BACKENDS)


    print("1/3 Gathering signals...")
    signals = gather_signals(args.name, args.company, args.title)
    if not signals:
        raise SystemExit("No signals found. If the log above shows search failures, you were likely "
                         "rate-limited: wait a minute and retry, or raise `pause` in gather_signals.")
    print(f"    found {len(signals)} signals")

    print("2/3 Scoring signals...")
    result, scores, best = score_signals(client, model, signals, args.name, args.title,
                                         args.company, args.offer)
    print(f"    offer fit: {result.offer_fit}/5 ({result.offer_fit_reason})")

    if result.offer_fit < MIN_OFFER_FIT:
        return no_draft(args, "IRRELEVANT OFFER", result.offer_fit_reason)
    if best is None:
        top = max(scores, key=lambda s: s.relevance, default=None)
        reason = f"No signal reached relevance {MIN_RELEVANCE}/5."
        if top:
            reason += f" Closest was signal [{top.index}] at {top.relevance}/5: {top.reason}"
        return no_draft(args, "NO STRONG HOOK", reason)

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
    out_dir = Path(args.out_dir)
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
    p.add_argument("--sender", default="[Your name]")
    p.add_argument("--provider", choices=PROVIDERS, default="openrouter")
    p.add_argument("--out-dir", default="out")
    run(p.parse_args())
