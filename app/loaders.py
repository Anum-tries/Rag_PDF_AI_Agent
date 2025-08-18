import os
from typing import List
from langchain_community.document_loaders import PyPDFLoader, TextLoader, CSVLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

def get_loader(file_path: str):
    ext = os.path.splitext(file_path)[1].lower()
    if ext == ".pdf":
        return PyPDFLoader(file_path)
    elif ext in [".txt", ".md"]:
        return TextLoader(file_path, encoding="utf-8")
    elif ext == ".csv":
        return CSVLoader(file_path)
    else:
        raise ValueError(f"Unsupported file format: {ext}")

def load_and_chunk_files(
    file_paths: List[str],
    chunk_size: int = 1000,
    chunk_overlap: int = 200
):
    all_chunks = []
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap
    )
    for path in file_paths:
        loader = get_loader(path)
        documents = loader.load()
        for doc in documents:
            doc.metadata["source"] = os.path.basename(path)
        chunks = splitter.split_documents(documents)
        all_chunks.extend(chunks)
    return all_chunks
