import streamlit as st
from langchain_core.messages import HumanMessage
from src.agent import build_agent

st.set_page_config(page_title="FinGuide - Financial Agentic RAG", page_icon="💸")
st.title("💸 FinGuide: Vietnamese Financial Agentic RAG")

if "agent" not in st.session_state:
    st.session_state.agent = build_agent()
if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if prompt := st.chat_input("Hỏi về chính sách tài chính hoặc tính lãi suất..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Đang suy nghĩ và tra cứu tài liệu..."):
            result = st.session_state.agent.invoke(
                {"messages": [HumanMessage(content=prompt)]}
            )
            raw_content = result["messages"][-1].content
            if isinstance(raw_content, list):
                reply = "\n".join(
                    b.get("text", "") for b in raw_content
                    if isinstance(b, dict) and b.get("type") == "text"
                )
            else:
                reply = str(raw_content)
            st.markdown(reply)

    st.session_state.messages.append({"role": "assistant", "content": reply})