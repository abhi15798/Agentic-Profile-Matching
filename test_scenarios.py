from langchain_core.messages import AIMessage, HumanMessage
from matching_agent import build_matching_agent, extract_text


def run_turn(agent, config, user_message: str | None = None, initial_state: dict | None = None):
    if initial_state is not None:
        stream = agent.stream(initial_state, config=config, stream_mode="values")
    else:
        print(f"\n{'='*70}\nUSER: {user_message}\n{'='*70}")
        agent.update_state(config, {"messages": [HumanMessage(content=user_message)]})
        stream = agent.stream(None, config=config, stream_mode="values")

    seen = set()
    for event in stream:
        if "messages" in event and event["messages"]:
            last = event["messages"][-1]
            if isinstance(last, AIMessage):
                text = extract_text(last.content)
                if text and text not in seen:
                    seen.add(text)
                    print(f"\n[AGENT]:\n{text}")


def run_all_test_scenarios():
    agent = build_matching_agent()
    config = {"configurable": {"thread_id": "test-suite-thread-01"}}

    sample_jd = """
    Senior Full-Stack AI Engineer
    Must-Have: 4+ years of experience with React, TypeScript, Python, and AWS.
    Nice-to-Have: LangGraph, Kubernetes, or Vector Databases.
    """

    # Scenario 1: Initial Multi-Round Screening (100 -> Top 10 -> Deep Analysis -> Hire/Borderline/No-Hire)
    print("\n>>> SCENARIO 1: Initial 3-Round Screening & Explainable Report")
    run_turn(agent, config, initial_state={"raw_jd": sample_jd})

    # Scenario 2: Natural Language Search Query
    print("\n>>> SCENARIO 2: Natural Language Filtering Query")
    run_turn(agent, config, user_message="Find me candidates with React and 3+ years experience who also know Vector Databases.")

    # Scenario 3: Side-by-Side Comparison Tool
    print("\n>>> SCENARIO 3: Head-to-Head Comparison of Top 3 Matches")
    run_turn(agent, config, user_message="Compare the top 3 matches side by side.")

    # Scenario 4: Ranking Explainability Query
    print("\n>>> SCENARIO 4: Explain Relative Ranking")
    run_turn(agent, config, user_message="Why did Arjun Patel rank higher than Jane Smith?")

    # Scenario 5: Iterative Refinement & Ranking Delta Explanation
    print("\n>>> SCENARIO 5: Mid-Conversation Requirement Adjustment & Re-Ranking")
    run_turn(
        agent,
        config,
        user_message="Update the requirements: Kubernetes is now a strict MUST-HAVE, and raise minimum experience to 5+ years.",
    )

    # Scenario 6: Tailored Interview Question Generation for Borderline Candidate
    print("\n>>> SCENARIO 6: Screening Interview Questions for Borderline Candidate")
    run_turn(agent, config, user_message="Generate screening interview questions for John Doe focusing on his gaps.")


if __name__ == "__main__":
    run_all_test_scenarios()