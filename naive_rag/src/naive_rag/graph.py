from langgraph.graph import END, START, StateGraph

from naive_rag.nodes import ReaderLLM, RewriterProtocol, read_node, retrieve_node, rewrite_node
from naive_rag.retrieval import RetrieverProtocol
from naive_rag.state import RAGState


def build_graph(rewriter: RewriterProtocol, retriever: RetrieverProtocol, reader: ReaderLLM):
    graph = StateGraph(RAGState)

    graph.add_node("rewrite", lambda s: rewrite_node(s, rewriter=rewriter))
    graph.add_node("retrieve", lambda s: retrieve_node(s, retriever=retriever))
    graph.add_node("read", lambda s: read_node(s, reader=reader))

    graph.add_edge(START, "rewrite")
    graph.add_edge("rewrite", "retrieve")
    graph.add_edge("retrieve", "read")
    graph.add_edge("read", END)

    return graph.compile()

