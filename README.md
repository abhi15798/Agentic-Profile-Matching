# AI Candidate Matching & Multi-Round Screening Agent (LangGraph)

## Project Structure
- `matching_agent.py` — LangGraph state machine, multi-round screening pipeline, custom tools (`extract_requirements`, `compare_candidates`, `generate_interview_questions`), and Mermaid diagram exporter.
- `app.py` — Interactive Streamlit chat interface with live job requirements sidebar.
- `test_scenarios.py` — Automated test suite executing 6 end-to-end conversational and iterative refinement flows.
- `state_machine_diagram.mmd` — Mermaid source for the agent workflow state machine.
- `requirements.txt` — Python dependencies.
- `.env.example` — Environment variable template for LLM API keys.

## Setup & Execution
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Configure API key:
   ```bash
   cp .env.example .env
   # Add your OPENAI_API_KEY (or GOOGLE_API_KEY if switching to ChatGoogleGenerativeAI)
   ```
3. Generate visual state machine diagram:
   ```bash
   python matching_agent.py
   ```
4. Run automated 6-scenario test suite:
   ```bash
   python test_scenarios.py
   ```
5. Launch Streamlit chat UI:
   ```bash
   streamlit run app.py
   ```
