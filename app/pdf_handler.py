import os
import streamlit as st
import tempfile

UPLOAD_DIR = "uploaded_files"
os.makedirs(UPLOAD_DIR, exist_ok=True)

def upload_pdfs():
    with st.sidebar:
        st.header("📁 Upload RAG PDFs")
        uploaded_files = st.file_uploader(
            "Choose PDF files",
            type="pdf",
            accept_multiple_files=True
        )
        submit = st.button("📥 Submit to DB")

        # Database options
        vectorstore_backend = st.radio(
            "Select Vectorstore Backend",
            ["Chroma", "FAISS"],
            index=0
        )
        chunk_size = st.slider("Chunk Size", 200, 1500, 500, step=50)
        overlap = st.slider("Chunk Overlap", 0, 500, 50, step=10)

    return uploaded_files, submit, vectorstore_backend, chunk_size, overlap

def save_uploaded_files(uploaded_files):
    """Save uploaded PDFs to persistent folder and return their paths."""
    file_paths = []
    for file in uploaded_files:
        file_path = os.path.join(UPLOAD_DIR, file.name)
        with open(file_path, "wb") as f:
            f.write(file.read())
        file_paths.append(file_path)
    return file_paths

def list_uploaded_files():
    """List all files in the upload folder."""
    return os.listdir(UPLOAD_DIR)

def delete_uploaded_file(filename):
    """Delete a specific uploaded PDF."""
    path = os.path.join(UPLOAD_DIR, filename)
    if os.path.exists(path):
        os.remove(path)
