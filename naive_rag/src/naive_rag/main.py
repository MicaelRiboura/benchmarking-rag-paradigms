import argparse

from dotenv import load_dotenv

from naive_rag.graph import build_graph
from naive_rag.nodes import PromptRewriter, ReaderLLM
from naive_rag.retrieval import SimpleRetriever


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Naive Rewrite-Retrieve-Read com LangGraph")
    parser.add_argument("question", type=str, help="Pergunta de entrada")
    return parser.parse_args()


def run(question: str) -> dict:
    load_dotenv()

    corpus = [
        "Nicholas Ray was an American film director best known for Rebel Without a Cause.",
        "Elia Kazan was an American film and theatre director, producer and screenwriter.",
        "Both Nicholas Ray and Elia Kazan worked as directors in cinema.",
        "HotpotQA is an open-domain question answering benchmark.",
    ]

    rewriter = PromptRewriter()
    retriever = SimpleRetriever(corpus=corpus)
    reader = ReaderLLM()

    app = build_graph(rewriter=rewriter, retriever=retriever, reader=reader)
    return app.invoke({"question": question})


def main() -> None:
    args = parse_args()
    result = run(args.question)

    print("\n=== Rewrite-Retrieve-Read ===")
    print(f"Pergunta original: {result.get('question', '')}")
    print(f"Query reescrita: {result.get('rewritten_query', '')}")
    print("Documentos recuperados:")
    for index, doc in enumerate(result.get("retrieved_docs", []), start=1):
        print(f"{index}. {doc}")
    print(f"Resposta final: {result.get('final_answer', '')}")


if __name__ == "__main__":
    main()

