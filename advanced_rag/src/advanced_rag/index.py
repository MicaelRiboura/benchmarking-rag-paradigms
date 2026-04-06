import os
from typing import Iterable, List

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings


def build_vector_store(corpus: Iterable[str]) -> FAISS:
    docs = [Document(page_content=text) for text in corpus]
    embeddings = OpenAIEmbeddings(
        model=os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
    )
    return FAISS.from_documents(docs, embedding=embeddings)


def similarity_search_by_hypothetical_doc(
    vector_store: FAISS, hypothetical_document: str, top_k: int = 4
) -> List[str]:
    docs = vector_store.similarity_search(query=hypothetical_document, k=top_k)
    return [doc.page_content for doc in docs]

