import os
import streamlit as st
from app.loaders import load_and_chunk_pdf
from app.vectorstore import store_chunks, get_vectorstore, get_bm25_retriever
from app.chain import build_llm_chain, retrieve_hybrid_docs, rerank_documents
from app.pdf_handler import upload_pdfs

# Set Streamlit page configuration
st.set_page_config(page_title="📄 Chat with PDF", layout="wide")
st.title("AI PDF Rag Agent: Chat with your PDF")

UPLOAD_DIR = "uploaded_files"
os.makedirs(UPLOAD_DIR, exist_ok=True)

# STEP 1: Upload PDF
pdf_file, submitted = upload_pdfs()

# STEP 2: Load + Index PDF if user submitted
if pdf_file and submitted:
    file_path = os.path.join(UPLOAD_DIR, pdf_file.name)
    with open(file_path, "wb") as f:
        f.write(pdf_file.read())

    st.sidebar.success(f"Uploaded: {pdf_file.name}")

    # Load, split, and embed PDF into chunks
    with st.spinner("🔍 Indexing PDF..."):
        chunks = load_and_chunk_pdf(file_path)
        st.success("✅ PDF indexed successfully!")

        # Store in vectorstore
        vectorstore = store_chunks(chunks)
        bm25 = get_bm25_retriever(chunks)
else:
    try:
        # Fallback to existing vectorstore on app restart
        chunks = []
        vectorstore = get_vectorstore()
    except:
        st.warning("⚠️ Please upload a PDF first.")
        st.stop()

# STEP 3: Question input (always visible)
st.header("💬 Ask a question")
query = st.text_input("Enter your question", key="user_question")

if query:
    # STEP 4: Retrieve documents (Hybrid search)
    retrieved_docs = retrieve_hybrid_docs(query, vectorstore)

    # STEP 5: Apply reranker
    reranked_docs = rerank_documents(query, retrieved_docs)

    # STEP 6: Build the chain
    chain = build_llm_chain()

    # Stream response into Streamlit
    st.subheader("🤖 Answer:")
    response_container = st.empty()
    response = chain.invoke({"question": query, "docs": reranked_docs})
    response_container.markdown(response)

    # STEP 7: Show retrieved chunks in the sidebar
    st.sidebar.subheader("🔍 Retrieved Chunks")

    if reranked_docs:
        for i, doc in enumerate(reranked_docs):
            st.sidebar.markdown(f"**Chunk {i+1}**")
            st.sidebar.caption(doc.page_content[:400])
    else:
        st.sidebar.info("No chunks retrieved yet.")

# Footer
st.markdown(
    """
    <hr style="margin-top: 40px; margin-bottom: 10px;">
    <div style="text-align: center; color: grey;">
        🚀 Project made by <b>Edeh Chinedu Daniel</b>
    </div>
    """,
    unsafe_allow_html=True,
)
