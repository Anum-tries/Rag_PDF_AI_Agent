import os
import streamlit as st
from dotenv import load_dotenv

from app.loaders import load_and_chunk_pdf
from app.vectorstore import store_chunks, get_vectorstore, get_bm25_retriever
from app.chain import build_llm_chain, retrieve_hybrid_docs, rerank_documents
from app.pdf_handler import upload_pdfs

# Load environment vars
load_dotenv()

# Pick backend: defaults to Chroma locally, FAISS on cloud if set in secrets
DEFAULT_BACKEND = os.getenv("VECTORSTORE", "chroma").lower()
if "VECTORSTORE" in st.secrets:  # override if running on Streamlit Cloud
    DEFAULT_BACKEND = st.secrets["VECTORSTORE"].lower()

st.set_page_config(page_title="📄 Chat with PDF", layout="wide")
st.title("AI PDF Rag Agent: Chat with your PDF")

UPLOAD_DIR = "uploaded_files"
os.makedirs(UPLOAD_DIR, exist_ok=True)

# STEP 1: Upload PDF
pdf_file, submitted = upload_pdfs()

vectorstore = None
chunks = []

# STEP 2: Load + Index
if pdf_file and submitted:
    file_path = os.path.join(UPLOAD_DIR, pdf_file.name)
    with open(file_path, "wb") as f:
        f.write(pdf_file.read())

    st.sidebar.success(f"Uploaded: {pdf_file.name}")

    with st.spinner("🔍 Indexing PDF..."):
        chunks = load_and_chunk_pdf(file_path)
        st.success("✅ PDF indexed successfully!")

        vectorstore = store_chunks(chunks, backend=DEFAULT_BACKEND)
        bm25 = get_bm25_retriever(chunks)

else:
    try:
        vectorstore = get_vectorstore(backend=DEFAULT_BACKEND)
    except Exception as e:
        st.warning(f"⚠️ Please upload a PDF first. ({e})")
        st.stop()

# STEP 3: Question input
if vectorstore:
    st.header("💬 Ask a question")
    query = st.text_input("Enter your question", key="user_question")

    if query:
        retrieved_docs = retrieve_hybrid_docs(query, vectorstore)
        reranked_docs = rerank_documents(query, retrieved_docs)
        chain = build_llm_chain()

        st.subheader("🤖 Answer:")
        response_container = st.empty()
        response = chain.invoke({"question": query, "docs": reranked_docs})
        response_container.markdown(response)

        st.sidebar.subheader("🔍 Retrieved Chunks")
        if reranked_docs:
            for i, doc in enumerate(reranked_docs):
                st.sidebar.markdown(f"**Chunk {i+1}**")
                st.sidebar.caption(doc.page_content[:400])
        else:
            st.sidebar.info("No chunks retrieved yet.")
