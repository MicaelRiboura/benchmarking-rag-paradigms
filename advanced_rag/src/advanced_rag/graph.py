from langgraph.graph import END, START, StateGraph

from advanced_rag.nodes import (
    answer_with_context_node,
    generate_hypothetical_doc_node,
    retrieve_with_hyde_node,
)
from advanced_rag.state import HyDEState


def build_graph(vector_store):
    graph = StateGraph(HyDEState)

    graph.add_node("generate_hypothetical_doc", generate_hypothetical_doc_node)
    graph.add_node(
        "retrieve_with_hyde", lambda state: retrieve_with_hyde_node(state, vector_store)
    )
    graph.add_node("answer_with_context", answer_with_context_node)

    graph.add_edge(START, "generate_hypothetical_doc")
    graph.add_edge("generate_hypothetical_doc", "retrieve_with_hyde")
    graph.add_edge("retrieve_with_hyde", "answer_with_context")
    graph.add_edge("answer_with_context", END)

    return graph.compile()

