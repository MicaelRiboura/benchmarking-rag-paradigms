from typing import List, TypedDict


class RAGState(TypedDict, total=False):
    question: str
    rewritten_query: str
    retrieved_docs: List[str]
    final_answer: str

