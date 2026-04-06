from typing import List, Protocol


class RetrieverProtocol(Protocol):
    def retrieve(self, query: str, top_k: int = 3) -> List[str]:
        ...


class SimpleRetriever:
    """Retriever minimo para validar arquitetura.

    Substitua por adaptadores reais (web search API, vector store, BM25 etc.).
    """

    def __init__(self, corpus: List[str]) -> None:
        self._corpus = corpus

    def retrieve(self, query: str, top_k: int = 3) -> List[str]:
        query_terms = {term.lower() for term in query.split() if term.strip()}
        scored = []
        for doc in self._corpus:
            doc_terms = set(doc.lower().split())
            score = len(query_terms.intersection(doc_terms))
            scored.append((score, doc))
        scored.sort(key=lambda item: item[0], reverse=True)
        return [doc for score, doc in scored if score > 0][:top_k]

