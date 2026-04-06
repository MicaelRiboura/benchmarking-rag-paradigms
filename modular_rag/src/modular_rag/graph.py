from langgraph.graph import END, START, StateGraph

from modular_rag.nodes import (
    critique_and_select_node,
    decide_retrieval_node,
    direct_answer_node,
    generate_candidates_node,
    retrieve_node,
)
from modular_rag.state import ModularRAGState


def _route_after_decision(state: ModularRAGState) -> str:
    return "retrieve" if state.get("should_retrieve") else "direct_answer"


def build_graph(vector_store):
    graph = StateGraph(ModularRAGState)

    graph.add_node("decide_retrieval", decide_retrieval_node)
    graph.add_node("retrieve", lambda state: retrieve_node(state, vector_store=vector_store))
    graph.add_node("generate_candidates", generate_candidates_node)
    graph.add_node("critique_and_select", critique_and_select_node)
    graph.add_node("direct_answer", direct_answer_node)

    graph.add_edge(START, "decide_retrieval")
    graph.add_conditional_edges(
        "decide_retrieval",
        _route_after_decision,
        {
            "retrieve": "retrieve",
            "direct_answer": "direct_answer",
        },
    )
    graph.add_edge("retrieve", "generate_candidates")
    graph.add_edge("generate_candidates", "critique_and_select")
    graph.add_edge("critique_and_select", END)
    graph.add_edge("direct_answer", END)

    return graph.compile()

