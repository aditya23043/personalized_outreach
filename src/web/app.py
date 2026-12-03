import json
import os
from datetime import datetime, timezone

import streamlit as st
from dotenv import load_dotenv

from database.db import init_db, save_run, list_runs
from services.search import search_prospect
from agents.signal_extractor import extract_signals
from agents.signal_scorer import score_signals
from agents.outreach_writer import write_outreach

load_dotenv()
init_db()

st.set_page_config(page_title="GTM Outreach Assistant", page_icon="🎯", layout="wide")
st.title("🎯 GTM Outreach Assistant")
st.caption("Research-backed personalised outreach · Human approval required")

with st.sidebar:
    st.header("Configuration")
    tavily_ok = bool(os.getenv("TAVILY_API_KEY"))
    llm_ok = bool(os.getenv("LLM_API_KEY"))
    st.write("Web research:", "🟢 Tavily configured" if tavily_ok else "🔴 TAVILY_API_KEY missing")
    st.write("LLM:", "🟢 API configured" if llm_ok else "🔴 LLM_API_KEY missing")
    st.caption("Set credentials in .env. No message is sent automatically.")
    st.divider()
    st.subheader("Pipeline")
    st.write("1. Web research")
    st.write("2. Signal extraction")
    st.write("3. Signal scoring")
    st.write("4. Draft generation")
    st.write("5. Human review")

tab_run, tab_history = st.tabs(["New research run", "Run history"])

with tab_run:
    left, right = st.columns([1, 1])
    with left:
        st.subheader("Prospect")
        person = st.text_input("Prospect name", placeholder="e.g. Jane Smith")
        role = st.text_input("Designation", placeholder="e.g. VP of Engineering")
        company = st.text_input("Company", placeholder="e.g. Acme")
        company_url = st.text_input("Company website (optional)", placeholder="https://...")
        context = st.text_area("What are you selling? (optional)", placeholder="Describe your product and ideal customer...")
        run = st.button("Research prospect", type="primary", disabled=not (person.strip() and company.strip()))
    with right:
        st.subheader("What this run does")
        st.markdown(
            "- Searches public web sources for the person and company.\n"
            "- Extracts dated, attributable signals.\n"
            "- Scores signals for relevance, recency and source quality.\n"
            "- Drafts an email grounded in the strongest signal.\n"
            "- Leaves the final decision to a human reviewer."
        )
        st.info("Use public information only. LinkedIn pages may block automated access; the pipeline relies on indexed public sources rather than bypassing access controls.")

    if run:
        if not tavily_ok or not llm_ok:
            st.error("Configure TAVILY_API_KEY and LLM_API_KEY in your .env file before running live research.")
        else:
            prospect = {"name": person.strip(), "role": role.strip(), "company": company.strip(),
                        "company_url": company_url.strip(), "offer_context": context.strip()}
            stages = st.status("Running research pipeline...", expanded=True)
            try:
                stages.write("① Searching public sources")
                research = search_prospect(prospect)
                stages.write(f"Found {len(research)} web results")

                stages.write("② Extracting factual signals")
                signals = extract_signals(prospect, research)
                stages.write(f"Extracted {len(signals)} candidate signals")

                stages.write("③ Scoring relevance and evidence quality")
                scored = score_signals(signals)
                ranked = sorted(scored, key=lambda x: x["score"], reverse=True)

                stages.write("④ Generating a source-grounded outreach draft")
                draft = write_outreach(prospect, ranked, context)

                run_data = {
                    "prospect": prospect,
                    "research": research,
                    "signals": ranked,
                    "draft": draft,
                    "created_at": datetime.now(timezone.utc).isoformat(),
                    "status": "Needs review",
                }
                run_id = save_run(run_data)
                st.session_state["current_run"] = run_data
                st.session_state["current_run_id"] = run_id
                stages.update(label="Pipeline completed", state="complete", expanded=False)
            except Exception as exc:
                stages.update(label="Pipeline failed", state="error", expanded=True)
                st.exception(exc)

    current = st.session_state.get("current_run")
    if current:
        st.divider()
        st.subheader("Research findings")
        st.caption(f"Run #{st.session_state.get('current_run_id')} · {current['prospect']['name']} at {current['prospect']['company']}")
        signals = current["signals"]
        if not signals:
            st.warning("No defensible personalisation signal was found. Do not invent one; consider researching manually.")
        for i, sig in enumerate(signals[:5], 1):
            with st.expander(f"{i}. {sig.get('headline', 'Untitled signal')} · score {sig.get('score', 0)}/100", expanded=(i == 1)):
                st.write(sig.get("why_it_matters", ""))
                st.write(f"**Date:** {sig.get('date') or 'Not established'}")
                st.write(f"**Evidence:** {sig.get('evidence_quote', 'No direct quote supplied')}")
                if sig.get("url"):
                    st.markdown(f"[Open source]({sig['url']})")
                st.caption(f"Confidence: {sig.get('confidence', 'unknown')} · Score breakdown: {sig.get('score_reason', '')}")

        st.subheader("Human review")
        draft = current["draft"]
        subject = st.text_input("Subject", value=draft.get("subject", ""), key="review_subject")
        body = st.text_area("Email draft", value=draft.get("body", ""), height=240, key="review_body")
        rationale = st.text_area("Why this angle was selected", value=draft.get("rationale", ""), height=90, key="review_rationale")
        c1, c2 = st.columns(2)
        with c1:
            if st.button("Approve draft", type="primary"):
                current["draft"] = {"subject": subject, "body": body, "rationale": rationale}
                current["status"] = "Approved"
                save_run(current, run_id=st.session_state.get("current_run_id"))
                st.session_state["current_run"] = current
                st.success("Draft approved and saved. It has NOT been sent.")
        with c2:
            if st.button("Reject draft"):
                current["status"] = "Rejected"
                save_run(current, run_id=st.session_state.get("current_run_id"))
                st.session_state["current_run"] = current
                st.warning("Draft rejected and saved. Nothing was sent.")

with tab_history:
    st.subheader("Previous runs")
    history = list_runs()
    if not history:
        st.caption("No runs yet.")
    else:
        for item in history:
            with st.expander(f"#{item['id']} · {item['prospect_name']} at {item['company']} · {item['status']} · {item['created_at']}"):
                st.write(item["summary"])
                if item.get("draft"):
                    st.markdown(f"**Subject:** {item['draft'].get('subject', '')}")
                    st.write(item["draft"].get("body", ""))
