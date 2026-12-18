"""
app.py
------
Streamlit interface for UniGuide / Emma, the academic advisor agent.
Handles: chat UI + history, sidebar controls, document upload, and
showing sources for RAG-grounded answers.
"""

from __future__ import annotations

import os
import tempfile

import streamlit as st
from dotenv import load_dotenv

from agent import DEFAULT_SYSTEM_PROMPT, new_conversation, run_agent_turn
from rag.chunking import chunk_document
from rag.document_loader import load_document
from rag.retrieval import VectorStore

load_dotenv()

st.set_page_config(page_title="UniGuide - Academic Advisor", page_icon=None)

INDEX_DIR = os.path.join("data", "index")


# ---------------------------------------------------------------------------
# Session state setup
# ---------------------------------------------------------------------------

if "system_prompt" not in st.session_state:
    st.session_state.system_prompt = DEFAULT_SYSTEM_PROMPT

if "messages" not in st.session_state:
    st.session_state.messages = new_conversation(st.session_state.system_prompt)

if "vector_store" not in st.session_state:
    # Try to pick up a previously built index (if the app was restarted).
    st.session_state.vector_store = VectorStore.load(INDEX_DIR)

if "indexed_files" not in st.session_state:
    # Documents already in a saved index count as indexed, so they are
    # listed in the sidebar and not embedded a second time on re-upload.
    st.session_state.indexed_files = st.session_state.vector_store.source_names()


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

with st.sidebar:
    st.header("Settings")

    new_system_prompt = st.text_area(
        "System prompt",
        value=st.session_state.system_prompt,
        height=220,
        help="Edit Emma's instructions. Applies to new messages in this conversation.",
    )
    if new_system_prompt != st.session_state.system_prompt:
        st.session_state.system_prompt = new_system_prompt
        # Update the system message in place without wiping the chat.
        if st.session_state.messages and st.session_state.messages[0]["role"] == "system":
            st.session_state.messages[0]["content"] = new_system_prompt

    temperature = st.slider("Temperature", min_value=0.0, max_value=1.5, value=0.3, step=0.1)
    max_tokens = st.slider("Max output tokens", min_value=100, max_value=1500, value=500, step=50)

    if st.button("New Conversation", use_container_width=True):
        st.session_state.messages = new_conversation(st.session_state.system_prompt)
        st.rerun()

    st.divider()
    st.subheader("Knowledge base")

    uploaded_file = st.file_uploader(
        "Upload a university document (.docx)", type=["docx", "txt"]
    )
    if uploaded_file is not None and uploaded_file.name not in st.session_state.indexed_files:
        with st.spinner(f"Indexing {uploaded_file.name}..."):
            suffix = os.path.splitext(uploaded_file.name)[1]
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                tmp.write(uploaded_file.getbuffer())
                tmp_path = tmp.name

            try:
                document = load_document(tmp_path, source_name=uploaded_file.name)
                chunks = chunk_document(document)
                st.session_state.vector_store.add_chunks(chunks)
                st.session_state.vector_store.save(INDEX_DIR)
                st.session_state.indexed_files.append(uploaded_file.name)
                st.success(f"Indexed {len(chunks)} chunks from {uploaded_file.name}.")
            except Exception as exc:  # surfaced to the student/dev, not swallowed
                st.error(f"Could not index this file: {exc}")
            finally:
                os.unlink(tmp_path)

    if st.session_state.indexed_files:
        st.caption("Indexed documents:")
        for name in st.session_state.indexed_files:
            st.caption(f"• {name}")
    else:
        st.caption("No document indexed yet. Upload the sample guide to enable document Q&A.")


# ---------------------------------------------------------------------------
# Main chat area
# ---------------------------------------------------------------------------

st.title("UniGuide")
st.caption("Ask Emma, your academic advisor, about policies, courses, prerequisites, or your GPA.")

# Render existing history (skip the system message).
for message in st.session_state.messages:
    if message["role"] == "system":
        continue
    if message["role"] == "tool":
        continue  # tool results are internal; shown via the "sources" expander below instead
    if message["role"] == "assistant" and not message.get("content"):
        continue  # an assistant turn that only requested a tool call has nothing to show
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        for source in message.get("sources", []):
            st.caption(f"Source: {source['source']} — {source['section']}")

user_input = st.chat_input("Ask a question, e.g. 'What is the attendance requirement?'")

if user_input:
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                result = run_agent_turn(
                    st.session_state.messages,
                    st.session_state.vector_store,
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
            except Exception as exc:
                result = {"reply": f"Sorry, something went wrong talking to the model: {exc}", "tool_calls": []}

        st.markdown(result["reply"])

        # Collect sources from any search_university_docs call in this turn.
        sources = []
        for call in result["tool_calls"]:
            if call["name"] == "search_university_docs" and call["result"].get("found"):
                for r in call["result"]["results"][:2]:
                    sources.append({"source": r["source"], "section": r["section"]})

        for source in sources:
            st.caption(f"Source: {source['source']} — {source['section']}")

        with st.expander("Tool activity (debug)"):
            if result["tool_calls"]:
                for call in result["tool_calls"]:
                    st.json(call)
            else:
                st.caption("No tool was called for this message.")

    # Attach sources to the last assistant message in history for re-rendering.
    if st.session_state.messages and st.session_state.messages[-1]["role"] == "assistant":
        st.session_state.messages[-1]["sources"] = sources
