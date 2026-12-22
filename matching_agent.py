import json
from pathlib import Path
from typing import Annotated, Any, Dict, List, Literal, TypedDict

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from pydantic import BaseModel, Field

load_dotenv()


def extract_text(content: Any) -> str:
    """Normalize AIMessage.content (str or Gemini list of content blocks) into a plain string."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and "text" in item:
                parts.append(item["text"])
        return "\n".join(parts)
    return str(content) if content else ""


# =====================================================================
# 1. MILESTONE 1 (FILE SYSTEM) & MILESTONE 2 (RAG) TOOLS
# Swap these bodies with your actual Milestone 1 & 2 implementations.
# =====================================================================

RESUME_DIR = Path("./resumes")
CANDIDATE_STORE: Dict[str, Dict[str, Any]] = {}
CURRENT_REQUIREMENTS: Dict[str, Any] = {}


@tool
def list_files(directory: str = "./resumes") -> List[str]:
    """[Milestone 1] List all resume or JD files in a directory."""
    target = Path(directory)
    if target.exists():
        return [str(p) for p in target.iterdir() if p.suffix.lower() in {".pdf", ".docx", ".txt", ".md"}]
    return [f"{directory}/candidate_{i:03d}.pdf" for i in range(1, 101)]


@tool
def read_file(file_path: str) -> str:
    """[Milestone 1] Read text content from a local JD or resume file."""
    path = Path(file_path)
    if path.exists():
        return path.read_text(encoding="utf-8", errors="ignore")
    return f"[Simulated content of {file_path}] Experienced software engineer skilled in React, TypeScript, Python, and cloud deployment."


@tool
def search_files(keyword: str, directory: str = "./resumes") -> List[str]:
    """[Milestone 1] Exact keyword grep across resume files."""
    matches = []
    target = Path(directory)
    if target.exists():
        for p in target.iterdir():
            if p.is_file() and keyword.lower() in p.read_text(encoding="utf-8", errors="ignore").lower():
                matches.append(str(p))
    return matches


@tool
def rag_search_resumes(query: str, top_k: int = 10) -> List[Dict[str, Any]]:
    """[Milestone 2] Semantic vector search returning the top_k most relevant resumes out of 100."""
    sample_pool = [
        {"candidate_id": "cand_001", "name": "John Doe", "years_exp": 5, "skills": ["React", "TypeScript", "Python", "AWS", "GraphQL"], "summary": "5 yrs Full-Stack Engineer; built high-scale React/TS frontends and Python FastAPI microservices on AWS."},
        {"candidate_id": "cand_002", "name": "Jane Smith", "years_exp": 4, "skills": ["React", "JavaScript", "Python", "Docker"], "summary": "4 yrs Software Developer; strong React UI work and Python REST APIs, limited AWS production ownership."},
        {"candidate_id": "cand_003", "name": "Arjun Patel", "years_exp": 6, "skills": ["React", "TypeScript", "Python", "AWS", "Kubernetes", "LangGraph"], "summary": "6 yrs Senior Engineer; led AI orchestration pipelines with LangGraph, Python, and React dashboards."},
        {"candidate_id": "cand_004", "name": "Elena Rostova", "years_exp": 3, "skills": ["React", "TypeScript", "Node.js", "AWS"], "summary": "3 yrs Frontend-leaning Full-Stack Dev; strong TypeScript/React, minimal Python backend experience."},
        {"candidate_id": "cand_005", "name": "Marcus Vance", "years_exp": 7, "skills": ["Python", "AWS", "Kubernetes", "PostgreSQL"], "summary": "7 yrs Backend & Cloud Architect; deep Python/AWS, only basic familiarity with React."},
        {"candidate_id": "cand_006", "name": "Priya Nair", "years_exp": 4, "skills": ["React", "TypeScript", "Python", "REST", "Vector DB"], "summary": "4 yrs Full-Stack Engineer; built RAG search apps using vector databases, Python, and React."},
        {"candidate_id": "cand_007", "name": "Liam O'Connor", "years_exp": 2, "skills": ["React", "Python", "HTML/CSS"], "summary": "2 yrs Junior Developer; solid React fundamentals and Flask APIs, lacks 4+ yrs and AWS."},
        {"candidate_id": "cand_008", "name": "Sophia Chen", "years_exp": 5, "skills": ["React", "TypeScript", "Go", "AWS", "GraphQL"], "summary": "5 yrs Systems & UI Engineer; strong React/TS/AWS, primary backend is Go rather than Python."},
        {"candidate_id": "cand_009", "name": "David Kim", "years_exp": 4, "skills": ["Angular", "Python", "Django", "AWS"], "summary": "4 yrs Web Developer; strong Python/Django and AWS, uses Angular instead of React."},
        {"candidate_id": "cand_010", "name": "Maya Lin", "years_exp": 5, "skills": ["React", "TypeScript", "Python", "AWS", "CI/CD"], "summary": "5 yrs Product Engineer; end-to-end delivery with React, TypeScript, Python, and AWS ECS."},
    ]
    for c in sample_pool:
        CANDIDATE_STORE[c["candidate_id"]] = c
    return sample_pool[:top_k]


# =====================================================================
# 2. STRUCTURED SCHEMAS & REQUIRED PART A TOOLS
# =====================================================================

class JobRequirements(BaseModel):
    role_title: str = Field(description="Target job title")
    must_have: List[str] = Field(description="Mandatory skills, tools, or qualifications")
    nice_to_have: List[str] = Field(description="Preferred or bonus qualifications")
    min_years_experience: int = Field(default=0, description="Minimum required years of experience")


class CandidateEvaluation(BaseModel):
    candidate_id: str
    name: str
    rank: int
    match_score: float = Field(description="0 to 100 composite match score")
    round_3_decision: Literal["Hire", "Borderline", "No-Hire"]
    strengths: List[str]
    gaps: List[str]
    improvement_suggestions: List[str] = Field(
        default_factory=list,
        description="Specific actionable advice for Borderline candidates to become Hire-ready",
    )
    reasoning: str = Field(description="Detailed justification for score and rank")


llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")


@tool
def extract_requirements(jd: str) -> Dict[str, Any]:
    """Parse a job description into structured must-have vs nice-to-have requirements."""
    structured = llm.with_structured_output(JobRequirements).invoke(
        [
            SystemMessage(content="Extract must-have vs nice-to-have hiring criteria from the JD."),
            HumanMessage(content=jd),
        ]
    )
    data = structured.model_dump()
    CURRENT_REQUIREMENTS.clear()
    CURRENT_REQUIREMENTS.update(data)
    return data


@tool
def compare_candidates(candidate_ids: List[str]) -> str:
    """Head-to-head comparison of candidates given a list of candidate_ids (e.g. ['cand_003', 'cand_001'])."""
    profiles = []
    for cid in candidate_ids:
        match = CANDIDATE_STORE.get(cid)
        if not match:
            for item in CANDIDATE_STORE.values():
                if cid.lower() in item.get("name", "").lower():
                    match = item
                    break
        if match:
            profiles.append(match)

    if not profiles:
        return f"No candidate records found for IDs: {candidate_ids}. Available IDs: {list(CANDIDATE_STORE.keys())}"

    prompt = (
        f"Compare these candidates head-to-head against the current job requirements.\n"
        f"Requirements: {json.dumps(CURRENT_REQUIREMENTS)}\n"
        f"Candidates: {json.dumps(profiles, indent=2)}\n\n"
        "Output a clear Markdown comparison table (Criteria | Candidate A | Candidate B ...) followed by "
        "a concise trade-off analysis explaining why the higher-ranked candidate leads."
    )
    return extract_text(llm.invoke([HumanMessage(content=prompt)]).content)


@tool
def generate_interview_questions(candidate_id: str) -> str:
    """Create targeted screening interview questions tailored to a candidate's gaps and strengths."""
    profile = CANDIDATE_STORE.get(candidate_id)
    if not profile:
        for item in CANDIDATE_STORE.values():
            if candidate_id.lower() in item.get("name", "").lower():
                profile = item
                break
    if not profile:
        return f"Candidate '{candidate_id}' not found in shortlist."

    prompt = (
        f"Generate 5 tailored technical & behavioral screening questions for {profile.get('name')} ({candidate_id}).\n"
        f"Job Requirements: {json.dumps(CURRENT_REQUIREMENTS)}\n"
        f"Candidate Evaluation: {json.dumps(profile, indent=2)}\n\n"
        "Target their specific gaps and verify claimed strengths. For each question include:\n"
        "- The Question\n- What Gap/Skill It Probes\n- Green Flag vs. Red Flag Answer Indicators"
    )
    return extract_text(llm.invoke([HumanMessage(content=prompt)]).content)


ALL_TOOLS = [
    list_files,
    read_file,
    search_files,
    rag_search_resumes,
    extract_requirements,
    compare_candidates,
    generate_interview_questions,
]


# =====================================================================
# 3. AGENT STATE DESIGN (PART A.1)
# =====================================================================

class AgentState(TypedDict):
    messages: Annotated[List[AnyMessage], add_messages]
    raw_jd: str
    job_requirements: Dict[str, Any]
    screening_round: int  # 1: Top 10/100, 2: Deep Analysis, 3: Final Hire/No-Hire
    shortlist: List[Dict[str, Any]]
    previous_rankings: List[Dict[str, Any]]
    final_report: str
    route_decision: Literal["re_rank", "await_human", "end"]


# =====================================================================
# 4. GRAPH NODES (PART A.2, PART B, PART C)
# =====================================================================

def parse_jd_node(state: AgentState) -> Dict[str, Any]:
    """Step 1: Parse JD from file path or raw text."""
    raw = state.get("raw_jd", "").strip()
    if raw.endswith((".pdf", ".docx", ".txt", ".md")):
        jd_text = read_file.invoke({"file_path": raw})
    else:
        jd_text = raw
    return {
        "raw_jd": jd_text,
        "messages": [AIMessage(content="**Step 1/5 — JD Parsed:** Loaded job description text.")],
    }


def extract_requirements_node(state: AgentState) -> Dict[str, Any]:
    """Step 2: Extract structured must-have vs nice-to-have requirements."""
    reqs = extract_requirements.invoke({"jd": state["raw_jd"]})
    msg = (
        f"**Step 2/5 — Requirements Extracted ({reqs.get('role_title')}):**\n"
        f"- **Must-Have:** {', '.join(reqs.get('must_have', []))}\n"
        f"- **Nice-to-Have:** {', '.join(reqs.get('nice_to_have', []))}\n"
        f"- **Min Experience:** {reqs.get('min_years_experience', 0)}+ years"
    )
    return {
        "job_requirements": reqs,
        "screening_round": 1,
        "messages": [AIMessage(content=msg)],
    }


def search_resumes_node(state: AgentState) -> Dict[str, Any]:
    """Step 3 (Multi-Round Screening Round 1): Screen 100 resumes down to top 10 via RAG."""
    reqs = state["job_requirements"]
    query = f"{reqs.get('role_title', '')} {' '.join(reqs.get('must_have', []))}"
    top_10 = rag_search_resumes.invoke({"query": query, "top_k": 10})
    return {
        "shortlist": top_10,
        "screening_round": 2,
        "messages": [
            AIMessage(content=f"**Step 3/5 — Round 1 Screening Complete:** Narrowed 100 resumes to top {len(top_10)} candidates.")
        ],
    }


def rank_candidates_node(state: AgentState) -> Dict[str, Any]:
    """Step 4 (Multi-Round Screening Rounds 2 & 3): Deep analysis + Hire/Borderline/No-Hire."""
    reqs = state["job_requirements"]
    candidates = state.get("shortlist", [])
    prior = state.get("shortlist", []) if state.get("previous_rankings") is not None else []

    class EvaluationBatch(BaseModel):
        evaluations: List[CandidateEvaluation]

    prompt = (
        "Perform Round 2 (Deep Technical & Experience Analysis) and Round 3 (Final Hire/Borderline/No-Hire Decision) "
        "on the top 10 candidates.\n\n"
        f"Job Requirements:\n{json.dumps(reqs, indent=2)}\n\n"
        f"Candidates:\n{json.dumps(candidates, indent=2)}\n\n"
        "Scoring Rules:\n"
        "- Weight Must-Haves heavily (70%) and Nice-to-Haves (30%).\n"
        "- Enforce minimum years of experience strictly.\n"
        "- Assign `round_3_decision`: 'Hire' (>=80), 'Borderline' (65-79), or 'No-Hire' (<65).\n"
        "- Highlight explicit strengths and gaps for every candidate.\n"
        "- For every 'Borderline' candidate, provide actionable `improvement_suggestions`."
    )

    result = llm.with_structured_output(EvaluationBatch).invoke([HumanMessage(content=prompt)])
    ranked = [ev.model_dump() for ev in sorted(result.evaluations, key=lambda x: x.rank)]

    for item in ranked:
        cid = item["candidate_id"]
        if cid in CANDIDATE_STORE:
            CANDIDATE_STORE[cid].update(item)
        else:
            CANDIDATE_STORE[cid] = item

    return {
        "previous_rankings": prior,
        "shortlist": ranked,
        "screening_round": 3,
        "messages": [
            AIMessage(content="**Step 4/5 — Rounds 2 & 3 Complete:** Deep analysis finished and Hire/Borderline/No-Hire decisions assigned.")
        ],
    }


def generate_report_node(state: AgentState) -> Dict[str, Any]:
    """Step 5 (Explainability): Generate detailed match report and explain any ranking shifts."""
    reqs = state["job_requirements"]
    shortlist = state["shortlist"]
    prev = state.get("previous_rankings", [])

    has_prior_ranks = bool(prev and isinstance(prev[0], dict) and "rank" in prev[0])
    delta_instruction = ""
    if has_prior_ranks:
        delta_instruction = (
            f"\nPrevious Rankings:\n{json.dumps(prev, indent=2)}\n"
            "IMPORTANT: Start the report with a '### Ranking Changes & Rationale' section explaining "
            "exactly which candidates moved up or down and why based on the updated criteria."
        )

    prompt = (
        "Write a clear, structured Markdown Candidate Match Report.\n"
        f"Requirements: {json.dumps(reqs)}\n"
        f"Ranked Candidates: {json.dumps(shortlist, indent=2)}\n"
        f"{delta_instruction}\n\n"
        "Include:\n"
        "1. Executive Summary Table (Rank, ID, Name, Score, Decision: Hire/Borderline/No-Hire)\n"
        "2. Detailed Candidate Breakdown (Strengths, Gaps, Reasoning, and Improvement Suggestions for Borderline candidates)"
    )
    report = extract_text(llm.invoke([HumanMessage(content=prompt)]).content)
    return {
        "final_report": report,
        "messages": [AIMessage(content=report)],
    }


def human_feedback_node(state: AgentState) -> Dict[str, Any]:
    """
    Human Feedback Loop Node:
    - Handles requirement updates (Iterative Refinement -> routes back to search_resumes)
    - Handles conversational Q&A & tool calls (compare_candidates, generate_interview_questions, etc.)
    """
    last_msg = state["messages"][-1]

    if isinstance(last_msg, ToolMessage):
        sys_msg = SystemMessage(
            content=(
                "Synthesize the tool output clearly for the recruiter. "
                f"Current Requirements: {json.dumps(state['job_requirements'])}"
            )
        )
        raw_reply = llm.invoke([sys_msg] + state["messages"])
        final_reply = AIMessage(content=extract_text(raw_reply.content))
        return {"route_decision": "await_human", "messages": [final_reply]}

    user_text = extract_text(last_msg.content) if isinstance(last_msg, HumanMessage) else ""
    if not user_text or user_text.strip().lower() in {"exit", "quit", "done"}:
        return {"route_decision": "end"}

    classifier_prompt = (
        "Classify the recruiter's message into one of two categories:\n"
        "1. 'RE_RANK': The user is changing, adding, or tightening job requirements, skills, or experience filters "
        "(e.g., 'Require Kubernetes', 'Change React experience to 5+ years', 'Find candidates with Go instead of Python').\n"
        "2. 'CHAT': The user is asking a question about current candidates, requesting a side-by-side comparison, "
        "asking why one candidate ranked higher than another, or asking for interview questions.\n\n"
        f"Current Requirements: {json.dumps(state['job_requirements'])}\n"
        f"Recruiter Message: {user_text}\n"
        "Respond ONLY with 'RE_RANK' or 'CHAT'."
    )
    classification = extract_text(llm.invoke([HumanMessage(content=classifier_prompt)]).content).strip().upper()

    if "RE_RANK" in classification:
        update_prompt = (
            "Update the structured job requirements based on the recruiter's new instruction.\n"
            f"Current Requirements: {json.dumps(state['job_requirements'])}\n"
            f"Recruiter Instruction: {user_text}"
        )
        new_reqs = llm.with_structured_output(JobRequirements).invoke([HumanMessage(content=update_prompt)]).model_dump()
        CURRENT_REQUIREMENTS.clear()
        CURRENT_REQUIREMENTS.update(new_reqs)
        return {
            "job_requirements": new_reqs,
            "route_decision": "re_rank",
            "messages": [
                AIMessage(
                    content=(
                        f"**Requirements Updated:** Must-Have = `{new_reqs['must_have']}`, "
                        f"Min Exp = `{new_reqs['min_years_experience']} yrs`. Re-screening and re-ranking candidates..."
                    )
                )
            ],
        }

    llm_tools = llm.bind_tools(ALL_TOOLS)
    sys_prompt = SystemMessage(
        content=(
            "You are an expert AI Recruiting Agent. Answer the recruiter's question accurately using the "
            "evaluated shortlist below and your available tools (`compare_candidates`, `generate_interview_questions`, "
            "`rag_search_resumes`, `read_file`, `search_files`).\n"
            f"Current Job Requirements: {json.dumps(state['job_requirements'])}\n"
            f"Evaluated Shortlist: {json.dumps(state['shortlist'])}"
        )
    )
    ai_reply = llm_tools.invoke([sys_prompt] + state["messages"])
    if not getattr(ai_reply, "tool_calls", None):
        ai_reply = AIMessage(content=extract_text(ai_reply.content))
    return {"route_decision": "await_human", "messages": [ai_reply]}


def feedback_router(state: AgentState) -> Literal["search_resumes", "tools", "await_input", "__end__"]:
    """Routes from human_feedback to re-ranking, tool execution, waiting for user input, or END."""
    if state.get("route_decision") == "end":
        return END
    if state.get("route_decision") == "re_rank":
        return "search_resumes"

    last_msg = state["messages"][-1]
    if isinstance(last_msg, AIMessage) and getattr(last_msg, "tool_calls", None):
        return "tools"

    return "await_input"


def await_input_node(state: AgentState) -> Dict[str, Any]:
    """No-op pause node; graph interrupts right before this node to wait for the next HumanMessage."""
    return {}


# =====================================================================
# 5. GRAPH BUILDER & VISUAL DIAGRAM GENERATOR
# =====================================================================

def build_matching_agent():
    workflow = StateGraph(AgentState)

    workflow.add_node("parse_jd", parse_jd_node)
    workflow.add_node("extract_requirements", extract_requirements_node)
    workflow.add_node("search_resumes", search_resumes_node)
    workflow.add_node("rank_candidates", rank_candidates_node)
    workflow.add_node("generate_report", generate_report_node)
    workflow.add_node("human_feedback", human_feedback_node)
    workflow.add_node("tools", ToolNode(ALL_TOOLS))
    workflow.add_node("await_input", await_input_node)

    workflow.add_edge(START, "parse_jd")
    workflow.add_edge("parse_jd", "extract_requirements")
    workflow.add_edge("extract_requirements", "search_resumes")
    workflow.add_edge("search_resumes", "rank_candidates")
    workflow.add_edge("rank_candidates", "generate_report")
    workflow.add_edge("generate_report", "await_input")

    workflow.add_edge("await_input", "human_feedback")

    workflow.add_conditional_edges(
        "human_feedback",
        feedback_router,
        {
            "search_resumes": "search_resumes",
            "tools": "tools",
            "await_input": "await_input",
            END: END,
        },
    )
    workflow.add_edge("tools", "human_feedback")

    memory = MemorySaver()
    return workflow.compile(checkpointer=memory, interrupt_before=["await_input"])


def export_state_diagram(output_png: str = "state_machine_diagram.png"):
    """Generates both Mermaid text and a PNG diagram directly from the compiled LangGraph."""
    agent = build_matching_agent()
    graph = agent.get_graph()
    mermaid_code = graph.draw_mermaid()
    Path("state_machine_diagram.mmd").write_text(mermaid_code, encoding="utf-8")
    try:
        png_bytes = graph.draw_mermaid_png()
        Path(output_png).write_bytes(png_bytes)
        print(f"Saved visual state machine diagram to {output_png}")
    except Exception as e:
        print(f"Saved Mermaid source to state_machine_diagram.mmd (PNG render skipped: {e})")


if __name__ == "__main__":
    export_state_diagram()