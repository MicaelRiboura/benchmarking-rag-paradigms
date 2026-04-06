import os
from typing import List, Protocol

from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI

from naive_rag.prompts import READ_PROMPT, REWRITE_PROMPT
from naive_rag.retrieval import RetrieverProtocol
from naive_rag.state import RAGState


class RewriterProtocol(Protocol):
    def rewrite(self, question: str) -> str:
        ...


class PromptRewriter:
    """Rewriter baseline por prompt (alinhado ao artigo)."""

    def __init__(self, model_name: str | None = None) -> None:
        self._llm = ChatOpenAI(
            model=model_name or os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
            temperature=0,
        )

    def rewrite(self, question: str) -> str:
        prompt = REWRITE_PROMPT.format(question=question)
        output = self._llm.invoke([HumanMessage(content=prompt)])
        return output.content.strip()


class ReaderLLM:
    """Reader congelado no pipeline Rewrite-Retrieve-Read."""

    def __init__(self, model_name: str | None = None) -> None:
        self._llm = ChatOpenAI(
            model=model_name or os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
            temperature=0,
        )

    def answer(self, question: str, docs: List[str]) -> str:
        context = "\n\n".join(docs) if docs else "No relevant context found."
        prompt = READ_PROMPT.format(question=question, context=context)
        output = self._llm.invoke([HumanMessage(content=prompt)])
        return output.content.strip()


def rewrite_node(state: RAGState, rewriter: RewriterProtocol) -> RAGState:
    question = state["question"]
    rewritten_query = rewriter.rewrite(question)
    return {"rewritten_query": rewritten_query}


def retrieve_node(state: RAGState, retriever: RetrieverProtocol) -> RAGState:
    query = state["rewritten_query"]
    docs = retriever.retrieve(query=query, top_k=3)
    return {"retrieved_docs": docs}


def read_node(state: RAGState, reader: ReaderLLM) -> RAGState:
    question = state["question"]
    docs = state.get("retrieved_docs", [])
    answer = reader.answer(question=question, docs=docs)
    return {"final_answer": answer}

