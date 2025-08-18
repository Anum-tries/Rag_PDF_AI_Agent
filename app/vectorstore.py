import os
import torch
from langchain_community.vectorstores import Chroma, FAISS
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.retrievers import BM25Retriever

# Persistent directory for Chroma vectorstore
PERSIST_DIR = "./chroma_store"
FAISS_PATH = "./faiss_index"

# Auto-detect device (CUDA if available, else CPU)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def get_embeddings():
    """
    Initialize HuggingFace embeddings with explicit device 
    to avoid meta tensor issues.
    """
    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={"device": DEVICE}
    )


def store_chunks(chunks, backend="chroma"):
    """
    Stores the given chunks in the selected vectorstore backend (Chroma or FAISS).
    Returns the vectorstore instance.
    """
    embeddings = get_embeddings()

    if backend == "chroma":
        # If the vectorstore already exists, append to it
        if os.path.exists(PERSIST_DIR) and os.listdir(PERSIST_DIR):
            vectorstore = Chroma(persist_directory=PERSIST_DIR, embedding_function=embeddings)
            vectorstore.add_documents(chunks)
            vectorstore.persist()
        else:
            vectorstore = Chroma.from_documents(
                documents=chunks,
                embedding=embeddings,
                persist_directory=PERSIST_DIR
            )
            vectorstore.persist()

    elif backend == "faiss":
        # Use FAISS as fallback
        if os.path.exists(FAISS_PATH):
            vectorstore = FAISS.load_local(FAISS_PATH, embeddings, allow_dangerous_deserialization=True)
            vectorstore.add_documents(chunks)
            vectorstore.save_local(FAISS_PATH)
        else:
            vectorstore = FAISS.from_documents(chunks, embeddings)
            vectorstore.save_local(FAISS_PATH)

    else:
        raise ValueError("Unsupported backend. Choose 'chroma' or 'faiss'.")

    return vectorstore


def get_bm25_retriever(chunks):
    """
    Initializes and returns a BM25Retriever from text chunks.
    Useful for keyword-based retrieval in hybrid search.
    """
    bm25 = BM25Retriever.from_documents(chunks)
    bm25.k = 4
    return bm25


def get_vectorstore(backend="chroma"):
    """
    Loads the existing vectorstore (Chroma or FAISS).
    Falls back to FAISS if Chroma fails.
    """
    embeddings = get_embeddings()

    try:
        if backend == "chroma" and os.path.exists(PERSIST_DIR) and os.listdir(PERSIST_DIR):
            return Chroma(persist_directory=PERSIST_DIR, embedding_function=embeddings)
    except Exception as e:
        print(f"[WARN] Chroma failed: {e}. Falling back to FAISS...")

    if os.path.exists(FAISS_PATH):
        return FAISS.load_local(FAISS_PATH, embeddings, allow_dangerous_deserialization=True)

    raise RuntimeError("No vectorstore found. Please upload and process a PDF first.")
