import os

from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI

from modular_rag.index import retrieve_passages
from modular_rag.prompts import (
    CRITIQUE_PROMPT,
    DECIDE_RETRIEVAL_PROMPT,
    DIRECT_ANSWER_PROMPT,
    GENERATE_WITH_DOC_PROMPT,
)
from modular_rag.state import ModularRAGState


def _llm() -> ChatOpenAI:
    return ChatOpenAI(
        model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
        temperature=0,
    )


def decide_retrieval_node(state: ModularRAGState) -> ModularRAGState:
    prompt = DECIDE_RETRIEVAL_PROMPT.format(question=state["question"])
    decision = _llm().invoke([HumanMessage(content=prompt)]).content.strip().upper()
    return {"should_retrieve": "RETRIEVE" in decision}


def retrieve_node(state: ModularRAGState, vector_store) -> ModularRAGState:
    docs = retrieve_passages(vector_store=vector_store, query=state["question"], top_k=4)
    return {"retrieved_docs": docs}


def generate_candidates_node(state: ModularRAGState) -> ModularRAGState:
    question = state["question"]
    docs = state.get("retrieved_docs", [])
    llm = _llm()

    candidates = []
    for doc in docs:
        prompt = GENERATE_WITH_DOC_PROMPT.format(question=question, passage=doc)
        answer = llm.invoke([HumanMessage(content=prompt)]).content.strip()
        candidates.append(answer)

    return {"candidate_answers": candidates}


def _safe_parse_score(raw_text: str) -> float:
    text = raw_text.strip().replace(",", ".")
    try:
        score = float(text)
    except ValueError:
        score = 0.0
    return max(0.0, min(1.0, score))


def critique_and_select_node(state: ModularRAGState) -> ModularRAGState:
    question = state["question"]
    docs = state.get("retrieved_docs", [])
    candidates = state.get("candidate_answers", [])
    llm = _llm()

    if not candidates:
        return {"final_answer": "Nao tenho contexto suficiente para responder com confianca.", "citations": []}

    scores = []
    for candidate, doc in zip(candidates, docs):
        prompt = CRITIQUE_PROMPT.format(
            question=question,
            passage=doc,
            candidate=candidate,
        )
        score_text = llm.invoke([HumanMessage(content=prompt)]).content
        scores.append(_safe_parse_score(score_text))

    best_index = max(range(len(scores)), key=lambda i: scores[i])
    best_answer = candidates[best_index]
    best_citation = docs[best_index]

    return {
        "critique_scores": scores,
        "final_answer": best_answer,
        "citations": [best_citation],
    }


def direct_answer_node(state: ModularRAGState) -> ModularRAGState:
    prompt = DIRECT_ANSWER_PROMPT.format(question=state["question"])
    answer = _llm().invoke([HumanMessage(content=prompt)]).content.strip()
    return {"final_answer": answer, "citations": []}

