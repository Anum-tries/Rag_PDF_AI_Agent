import os
import torch
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.retrievers import BM25Retriever

# Persistent FAISS index path
FAISS_PATH = "./faiss_index"

# Auto-detect device safely
if torch.cuda.is_available():
    try:
        torch.zeros(1).cuda()  # Test if CUDA works
        DEVICE = "cuda"
    except Exception:
        DEVICE = "cpu"
else:
    DEVICE = "cpu"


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
    Stores chunks in FAISS with HuggingFace embeddings.
    Returns the FAISS vectorstore instance.
    """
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
    """
    Returns a BM25 retriever for keyword-based retrieval.
    """
    bm25 = BM25Retriever.from_documents(chunks)
    bm25.k = 4
    return bm25


def get_vectorstore():
    """
    Loads existing FAISS vectorstore without reprocessing PDFs.
    """
    embeddings = get_embeddings()

    if os.path.exists(FAISS_PATH):
        return FAISS.load_local(FAISS_PATH, embeddings, allow_dangerous_deserialization=True)

    raise RuntimeError("No FAISS vectorstore found. Please upload and process a PDF first.")
