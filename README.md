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

## 5–6 Minute Demo Video Recording Guide
- **0:00 – 0:50 | Architecture & State Machine:** Show `state_machine_diagram.png` and `AgentState` (`messages`, `job_requirements`, `shortlist`, `previous_rankings`).
- **0:50 – 2:00 | Multi-Round Screening:** Run initial JD screening in Streamlit (`parse_jd` -> `extract_requirements` -> Round 1 Top 10/100 -> Rounds 2 & 3 Hire/Borderline/No-Hire + Borderline improvement suggestions).
- **2:00 – 3:30 | Interactive Tool Calling:** Run *"Compare the top 3 matches side by side"*, *"Why did Arjun Patel rank higher than Jane Smith?"*, and *"Generate screening interview questions for John Doe"*.
- **3:30 – 5:00 | Iterative Refinement:** Update requirements mid-chat (*"Make Kubernetes a strict must-have and require 5+ years experience"*) and show the automatic re-ranking + **Ranking Changes & Rationale** delta explanation.
- **5:00 – 5:30 | Wrap-Up:** Show `test_scenarios.py` output in terminal.
