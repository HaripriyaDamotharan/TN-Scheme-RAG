from __future__ import annotations

import streamlit as st

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
from main import (TN_SCHEME_URL, TN_SCHEME_HTML_FILE, TN_DEPARTMENT_NAME,
                  Neo4jStore, sensitive_data_warning, validate_user_input,
                  ingest_scheme_source, generate_answer, rewrite_question,
                  format_memory, maybe_update_summary, build_context, retrieve_hybrid)


st.set_page_config(page_title="Tamil Nadu Schemes Assistant", page_icon="🏛️", layout="wide")
st.title("🏛️ Tamil Nadu Government Schemes Assistant")
st.caption("Hybrid RAG: Vector Search + BM25 + Knowledge Graph + Conversation Memory")
st.info("This is an educational assistant. Always verify eligibility, benefits, dates and application rules on the official government source.")

if "messages" not in st.session_state:
    st.session_state.messages = []
if "memory_summary" not in st.session_state:
    st.session_state.memory_summary = ""
if "db_store" not in st.session_state:
    st.session_state.db_store = None

with st.sidebar:
    st.header("Knowledge base")
    st.write("Source URL:")
    st.code(TN_SCHEME_URL, language="text")
    st.caption("Department label: " + TN_DEPARTMENT_NAME)
    if TN_SCHEME_HTML_FILE:
        st.caption("Local HTML fallback: " + TN_SCHEME_HTML_FILE)
    if st.button("1. Connect to Neo4j", use_container_width=True):
        try:
            store = Neo4jStore()
            store.ensure_schema()
            st.session_state.db_store = store
            st.success("Connected to Neo4j and checked indexes.")
        except Exception as exc:
            st.error(f"Connection failed: {exc}")

    if st.button("2. Ingest government scheme page", use_container_width=True):
        if st.session_state.db_store is None:
            st.warning("Connect to Neo4j first.")
        else:
            try:
                with st.status("Downloading, chunking, embedding and indexing source pages...", expanded=True) as status:
                    stats = ingest_scheme_source(st.session_state.db_store)
                    status.update(label="Ingestion complete", state="complete")
                st.success(
                    f"Indexed {stats['pages']} pages, {stats['chunks']} chunks, "
                    f"{stats['entities_extracted']} entities and {stats['relations_extracted']} relationships."
                )
            except Exception as exc:
                st.error(str(exc))
                st.markdown(
                    "**If the page redirects to the portal homepage:** open the exact scheme URL in Chrome, "
                    "use **File → Save As… → Webpage, HTML Only**, place the file in `data/`, and set "
                    "`TN_SCHEME_HTML_FILE=data/your_file.html` in `.env`. Restart Streamlit and ingest again."
                )

    if st.button("Clear this chat", use_container_width=True):
        st.session_state.messages = []
        st.session_state.memory_summary = ""
        st.rerun()

    st.divider()
    st.caption("The chat history is stored in this Streamlit session. It is not a permanent user profile and may be lost when the session ends.")

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

question = st.chat_input("Ask about Tamil Nadu government schemes...")
if question:
    ok, cleaned = validate_user_input(question)
    if not ok:
        st.warning(cleaned)
    else:
        warning = sensitive_data_warning(cleaned)
        if warning:
            st.warning(warning)
        elif st.session_state.db_store is None:
            st.error("Connect to Neo4j and ingest the source page using the sidebar first.")
        else:
            st.session_state.messages.append({"role": "user", "content": cleaned})
            with st.chat_message("user"):
                st.markdown(cleaned)
            with st.chat_message("assistant"):
                try:
                    memory_context = format_memory(
                        st.session_state.memory_summary,
                        st.session_state.messages[:-1],
                    )
                    standalone = rewrite_question(cleaned, memory_context)
                    with st.expander("Retrieval diagnostics", expanded=False):
                        st.write("Standalone retrieval query:", standalone)
                    results = retrieve_hybrid(st.session_state.db_store, standalone, memory_context)
                    context = build_context(results)
                    answer = generate_answer(cleaned, context, memory_context)
                    st.markdown(answer)
                    with st.expander("Retrieved evidence", expanded=False):
                        st.json(results.get("debug", {}))
                        for item in results.get("chunks", []):
                            st.markdown(f"**{item.get('page_title', 'Source page')}**")
                            st.write(item.get("text", ""))
                            st.caption(item.get("source_url", ""))
                        for row in results.get("graph_paths", [])[:10]:
                            st.write(row.get("path_nodes", []), row.get("path_relations", []))
                except Exception as exc:
                    answer = f"I encountered an error while processing your question: {exc}"
                    st.error(answer)
            st.session_state.messages.append({"role": "assistant", "content": answer})
            st.session_state.memory_summary, st.session_state.messages = maybe_update_summary(
                st.session_state.memory_summary,
                st.session_state.messages,
            )
