import os

from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI

from advanced_rag.index import similarity_search_by_hypothetical_doc
from advanced_rag.prompts import ANSWER_PROMPT, HYDE_PROMPT
from advanced_rag.state import HyDEState


def _build_llm() -> ChatOpenAI:
    return ChatOpenAI(
        model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
        temperature=0,
    )


def generate_hypothetical_doc_node(state: HyDEState) -> HyDEState:
    llm = _build_llm()
    prompt = HYDE_PROMPT.format(question=state["question"])
    output = llm.invoke([HumanMessage(content=prompt)])
    return {"hypothetical_document": output.content.strip()}


def retrieve_with_hyde_node(state: HyDEState, vector_store) -> HyDEState:
    hypothetical_document = state["hypothetical_document"]
    docs = similarity_search_by_hypothetical_doc(
        vector_store=vector_store,
        hypothetical_document=hypothetical_document,
        top_k=4,
    )
    return {"retrieved_docs": docs}


def answer_with_context_node(state: HyDEState) -> HyDEState:
    llm = _build_llm()
    context = "\n\n".join(state.get("retrieved_docs", []))
    if not context:
        context = "No context found."
    prompt = ANSWER_PROMPT.format(question=state["question"], context=context)
    output = llm.invoke([HumanMessage(content=prompt)])
    return {"final_answer": output.content.strip()}

