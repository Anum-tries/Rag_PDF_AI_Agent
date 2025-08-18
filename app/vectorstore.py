import os
import torch
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings

# Path to store FAISS index
FAISS_PATH = "./faiss_index"

# Auto-detect device (CUDA if available, else CPU)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def get_embeddings():
    """
    Initialize HuggingFace embeddings with explicit device.
    """
    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={"device": DEVICE}
    )


def store_chunks(chunks):
    """
    Stores the given chunks in FAISS with HuggingFace embeddings.
    Returns the FAISS vectorstore instance.
    """
    embeddings = get_embeddings()

    if os.path.exists(FAISS_PATH):
        # Load existing index and add new documents
        vectorstore = FAISS.load_local(FAISS_PATH, embeddings, allow_dangerous_deserialization=True)
        vectorstore.add_documents(chunks)
        vectorstore.save_local(FAISS_PATH)
    else:
        # Create new FAISS index
        vectorstore = FAISS.from_documents(chunks, embeddings)
        vectorstore.save_local(FAISS_PATH)

    return vectorstore


def get_bm25_retriever(chunks):
    """
    Initializes and returns a BM25Retriever from text chunks.
    Useful for keyword-based retrieval in hybrid search.
    """
    from langchain_community.retrievers import BM25Retriever
    bm25 = BM25Retriever.from_documents(chunks)
    bm25.k = 4
    return bm25


def get_vectorstore():
    """
    Loads the existing FAISS vectorstore.
    """
    embeddings = get_embeddings()
    if os.path.exists(FAISS_PATH):
        return FAISS.load_local(FAISS_PATH, embeddings, allow_dangerous_deserialization=True)
    else:
        raise RuntimeError("No FAISS vectorstore found. Please upload and process PDFs first.")
