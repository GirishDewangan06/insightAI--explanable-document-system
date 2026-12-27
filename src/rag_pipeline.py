
import numpy as np
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer, util
from langchain_text_splitters import RecursiveCharacterTextSplitter
import streamlit as st


@st.cache_resource
def get_embedder():
    return SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")


def load_pdf_chunks(file):
    reader = PdfReader(file)
    pages = []

    for page_number, page in enumerate(reader.pages, 1):
        text = page.extract_text() or ""

        if text.strip():
            pages.append((page_number, text.strip()))

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=60
    )

    chunks = []

    for page_number, text in pages:
        parts = splitter.split_text(text)

        for part in parts:
            if part.strip():
                chunks.append({
                    "text": part.strip(),
                    "page": page_number
                })

    if not chunks:
        raise ValueError(
            "No readable text was found in the PDF. "
            "Please upload a text-based PDF."
        )

    return chunks


def retrieve_chunks(query, chunks, top_k=4):
    if not isinstance(query, str) or not query.strip():
        raise ValueError("Query must be a non-empty string.")

    if not chunks:
        raise ValueError("No document chunks are available.")

    corpus = [
        chunk["text"]
        for chunk in chunks
        if isinstance(chunk, dict)
        and isinstance(chunk.get("text"), str)
        and chunk["text"].strip()
    ]

    if not corpus:
        raise ValueError("No valid text chunks are available for retrieval.")

    embedder = get_embedder()

    corpus_embeddings = embedder.encode(
        corpus,
        convert_to_tensor=True,
        show_progress_bar=False
    )

    query_embedding = embedder.encode(
        query.strip(),
        convert_to_tensor=True,
        show_progress_bar=False
    )

    scores = util.cos_sim(
        query_embedding,
        corpus_embeddings
    )[0].cpu().numpy()

    top_k = max(1, min(top_k, len(corpus)))

    selected_indices = np.argsort(scores)[::-1][:top_k]

    retrieved = [
        (chunks[int(index)], float(scores[int(index)]))
        for index in selected_indices
    ]

    return embedder, retrieved