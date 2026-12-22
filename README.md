# AI Candidate Matching & Multi-Round Screening Agent (LangGraph)

An autonomous, explainable candidate screening and recruitment assistant built with **LangGraph**, **Google Gemini (`gemini-3.5-flash-lite`)**, and **Streamlit**.

## Demo Video
- **5–6 Minute Walkthrough:** [Insert Your Google Drive / Unlisted YouTube Link Here]

## Agent Architecture & State Machine

![State Machine Diagram](state_machine_diagram.png)

### State Design (`AgentState`)
The LangGraph workflow maintains persistent state across multi-turn conversations using `MemorySaver` checkpointing:
- **`messages`**: Full conversational history managed via `add_messages`.
- **`job_requirements`**: Structured extraction separating `must_have`, `nice_to_have`, and `min_years_experience`.
- **`screening_round`**: Tracks progress across the 3-stage evaluation funnel.
- **`shortlist`**: Ranked candidates with match scores, strengths, gaps, improvement suggestions, and `Hire` / `Borderline` / `No-Hire` decisions.
- **`previous_rankings`**: Snapshot of prior scores used to explain ranking deltas when criteria change mid-conversation.

## Key Capabilities
- **Multi-Round Screening Funnel:**
  1. **Round 1 (Initial Screen):** Narrows 100 resumes down to the top 10 using semantic RAG retrieval (`rag_search_resumes`).
  2. **Round 2 (Deep Analysis):** Evaluates the top 10 candidates against weighted must-have (70%) and nice-to-have (30%) criteria.
  3. **Round 3 (Final Recommendation):** Assigns `Hire`, `Borderline`, or `No-Hire` statuses alongside actionable improvement suggestions for borderline candidates.
- **Interactive Conversational Q&A:**
  - Natural language filtering (e.g., *"Find me candidates with React and 3+ years experience"*).
  - Side-by-side candidate comparisons (`compare_candidates`).
  - Relative ranking explanations (e.g., *"Why did Arjun Patel rank higher than Jane Smith?"*).
  - Gap-targeted screening interview question generation (`generate_interview_questions`).
- **Iterative Refinement:** Adjusts requirements dynamically mid-conversation, loops back through search and ranking, and generates a **Ranking Changes & Rationale** breakdown.

## Project Structure
- `matching_agent.py` — LangGraph state machine, multi-round screening pipeline, custom tools (`extract_requirements`, `compare_candidates`, `generate_interview_questions`), and Mermaid/PNG diagram exporter.
- `app.py` — Interactive Streamlit chat interface with a live job requirements state sidebar.
- `test_scenarios.py` — Automated test suite executing 6 end-to-end conversational and iterative refinement flows.
- `test_results.txt` — Captured execution log of all 6 test scenarios.
- `state_machine_diagram.png` — Visual state machine diagram generated from the compiled LangGraph.
- `state_machine_diagram.mmd` — Mermaid source definition for the workflow graph.
- `requirements.txt` — Python package dependencies.
- `.env.example` — Environment variable template for LLM API keys.

## Setup & Execution

1. **Install dependencies:**
   ```bash
   python -m pip install -r requirements.txt
