from typing import List, TypedDict


class ModularRAGState(TypedDict, total=False):
    question: str
    should_retrieve: bool
    retrieved_docs: List[str]
    candidate_answers: List[str]
    critique_scores: List[float]
    final_answer: str
    citations: List[str]

