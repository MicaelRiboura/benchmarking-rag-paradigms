from typing import List, TypedDict


class HyDEState(TypedDict, total=False):
    question: str
    hypothetical_document: str
    retrieved_docs: List[str]
    final_answer: str

