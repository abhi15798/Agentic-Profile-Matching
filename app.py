import uuid
import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage
from matching_agent import build_matching_agent, extract_text

st.set_page_config(page_title="AI Candidate Matching Agent", layout="wide")
st.title("AI Resume Screening & Candidate Matching Agent")

if "agent" not in st.session_state:
    st.session_state.agent = build_matching_agent()
    st.session_state.thread_id = str(uuid.uuid4())
    st.session_state.chat_history = []
    st.session_state.initialized = False

config = {"configurable": {"thread_id": st.session_state.thread_id}}

with st.sidebar:
    st.header("1. Job Description Input")
    default_jd = (
        "Senior Full-Stack Engineer\n"
        "Must-Have: 4+ years experience in React, TypeScript, Python, and AWS deployment.\n"
        "Nice-to-Have: Experience with LangGraph, Kubernetes, or Vector Databases."
    )
    jd_input = st.text_area("Paste Job Description or File Path:", value=default_jd, height=180)

    if st.button("Run Initial Multi-Round Screening", type="primary"):
        st.session_state.thread_id = str(uuid.uuid4())
        config = {"configurable": {"thread_id": st.session_state.thread_id}}
        st.session_state.chat_history = []

        with st.spinner("Running 3-Round Screening Pipeline..."):
            for event in st.session_state.agent.stream({"raw_jd": jd_input}, config=config, stream_mode="values"):
                if "messages" in event and event["messages"]:
                    last = event["messages"][-1]
                    if isinstance(last, AIMessage):
                        text = extract_text(last.content)
                        if text and (not st.session_state.chat_history or st.session_state.chat_history[-1]["content"] != text):
                            st.session_state.chat_history.append({"role": "assistant", "content": text})
        st.session_state.initialized = True

    if st.session_state.initialized:
        current_state = st.session_state.agent.get_state(config).values
        st.divider()
        st.header("2. Active Requirements State")
        st.json(current_state.get("job_requirements", {}))

for msg in st.session_state.chat_history:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if prompt := st.chat_input("Ask to compare candidates, explain rankings, generate interview questions, or adjust requirements..."):
    if not st.session_state.initialized:
        st.warning("Please click 'Run Initial Multi-Round Screening' in the sidebar first.")
    else:
        st.session_state.chat_history.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Agent reasoning..."):
                st.session_state.agent.update_state(config, {"messages": [HumanMessage(content=prompt)]})
                responses = []
                for event in st.session_state.agent.stream(None, config=config, stream_mode="values"):
                    if "messages" in event and event["messages"]:
                        last = event["messages"][-1]
                        if isinstance(last, AIMessage):
                            text = extract_text(last.content)
                            if text and (not responses or responses[-1] != text):
                                responses.append(text)

                final_text = "\n\n---\n\n".join(responses)
                st.markdown(final_text)
                st.session_state.chat_history.append({"role": "assistant", "content": final_text})