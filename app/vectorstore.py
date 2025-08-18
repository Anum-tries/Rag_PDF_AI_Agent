import os
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.retrievers import BM25Retriever

# FAISS persistent path
FAISS_PATH = "./faiss_index"

def get_embeddings():
    """
    Force CPU for HuggingFace embeddings to avoid Streamlit Cloud errors.
    """
    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={"device": "cpu"}  # Always CPU on Streamlit Cloud
    )

def store_chunks(chunks):
    embeddings = get_embeddings()

    if os.path.exists(FAISS_PATH):
        vectorstore = FAISS.load_local(FAISS_PATH, embeddings, allow_dangerous_deserialization=True)
        vectorstore.add_documents(chunks)
        vectorstore.save_local(FAISS_PATH)
    else:
        vectorstore = FAISS.from_documents(chunks, embeddings)
        vectorstore.save_local(FAISS_PATH)

    return vectorstore

def get_bm25_retriever(chunks):
    bm25 = BM25Retriever.from_documents(chunks)
    bm25.k = 4
    return bm25

def get_vectorstore():
    embeddings = get_embeddings()
    if os.path.exists(FAISS_PATH):
        return FAISS.load_local(FAISS_PATH, embeddings, allow_dangerous_deserialization=True)
    raise RuntimeError("No FAISS vectorstore found. Please upload and process a PDF first.")
import os
import torch
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.retrievers import BM25Retriever

# Persistent path for FAISS index
FAISS_PATH = "./faiss_index"

# Force CPU usage to avoid meta tensor / CUDA issues
DEVICE = "cpu"


def get_embeddings():
    """
    Initialize HuggingFace embeddings on CPU to avoid NotImplementedError
    in environments without CUDA.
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

    # If FAISS index exists, load and append
    if os.path.exists(FAISS_PATH):
        vectorstore = FAISS.load_local(FAISS_PATH, embeddings, allow_dangerous_deserialization=True)
        vectorstore.add_documents(chunks)
        vectorstore.save_local(FAISS_PATH)
    else:
        vectorstore = FAISS.from_documents(chunks, embeddings)
        vectorstore.save_local(FAISS_PATH)

    return vectorstore


def get_bm25_retriever(chunks):
    """
    Initializes a BM25 retriever for keyword-based retrieval.
    """
    bm25 = BM25Retriever.from_documents(chunks)
    bm25.k = 4  # number of top results to retrieve
    return bm25


def get_vectorstore():
    """
    Loads the existing FAISS vectorstore from disk.
    Raises an error if it doesn't exist.
    """
    embeddings = get_embeddings()
    if os.path.exists(FAISS_PATH):
        return FAISS.load_local(FAISS_PATH, embeddings, allow_dangerous_deserialization=True)
    else:
        raise RuntimeError("No FAISS vectorstore found. Please upload and process PDFs first.")
