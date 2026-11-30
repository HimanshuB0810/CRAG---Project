import os
import tempfile
import streamlit as st
from dotenv import load_dotenv

from crag.config import validate_environment
from crag.ingestion import build_vector_store
from crag.chains import build_llm
from crag.graph import build_crag_graph

load_dotenv()

st.set_page_config(page_title="Corrective RAG", page_icon="🔎", layout="wide")
st.title("Corrective Retrieval-Augmented Generation")
st.caption("Upload a PDF, ask a question, and inspect the CRAG retrieval and refinement pipeline.")

with st.sidebar:
    st.header("Configuration")
    st.write("**Retriever:** FAISS similarity search")
    st.write("**Retrieved chunks:** 4")
    st.write("**Document relevance threshold:** 0.3")
    

uploaded_file = st.file_uploader("Upload a PDF document", type=["pdf"])
question = st.text_area("Enter your question", placeholder="Ask a question about the uploaded document...", height=100)
run = st.button("Run CRAG", type="primary", disabled=(uploaded_file is None or not question.strip()))

if run:
    try:
        validate_environment()
        with st.spinner("Building the document index..."):
            suffix = ".pdf"
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                tmp.write(uploaded_file.getvalue())
                pdf_path = tmp.name

            try:
                vector_store, page_count, chunk_count = build_vector_store(pdf_path)
            finally:
                os.unlink(pdf_path)

        st.success(f"Indexed {page_count} PDF pages into {chunk_count} chunks.")

        with st.spinner("Running the CRAG workflow..."):
            llm = build_llm()
            graph = build_crag_graph(
                retriever=vector_store.as_retriever(
                    search_type="similarity", search_kwargs={"k": 4}
                ),
                llm=llm,
            )
            initial_state = {
                "question": question.strip(),
                "docs": [],
                "good_docs": [],
                "verdict": "",
                "reason": "",
                "strips": [],
                "kept_strips": [],
                "refined_context": "",
                "web_docs": [],
                "web_query": "",
                "answer": "",
            }
            result = graph.invoke(initial_state)

        st.subheader("Answer")
        answer = result.get("answer", "")
        st.markdown(getattr(answer, "content", str(answer)))

        left, right = st.columns(2)
        with left:
            st.metric("Document evaluation", result.get("verdict", "N/A"))
            st.write(result.get("reason", ""))
        with right:
            st.metric("Retrieved chunks", len(result.get("docs", [])))
            st.metric("Retained sentences", len(result.get("kept_strips", [])))

        with st.expander("1. Retrieved documents"):
            for i, doc in enumerate(result.get("docs", []), start=1):
                st.markdown(f"**Chunk {i}**")
                st.write(doc.page_content)
                st.caption(f"Metadata: {doc.metadata}")

        with st.expander("2. Documents retained by the evaluator"):
            for i, doc in enumerate(result.get("good_docs", []), start=1):
                st.markdown(f"**Relevant document {i}**")
                st.write(doc.page_content)

        with st.expander("3. Web search details"):
            st.write("Rewritten query:", result.get("web_query") or "Not used")
            for i, doc in enumerate(result.get("web_docs", []), start=1):
                st.markdown(f"**Web result {i}**")
                st.write(doc.page_content)

        with st.expander("4. Sentence-level refinement"):
            st.write("**Decomposed sentences**")
            for sentence in result.get("strips", []):
                st.write(f"- {sentence}")
            st.write("**Sentences retained by the filter**")
            for sentence in result.get("kept_strips", []):
                st.write(f"- {sentence}")

        with st.expander("5. Final refined context"):
            st.write(result.get("refined_context", ""))

    except Exception as exc:
        st.error(f"CRAG execution failed: {exc}")
        st.exception(exc)
else:
    st.info("Upload a PDF and enter a question to start.")
