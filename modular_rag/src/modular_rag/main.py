import argparse

from dotenv import load_dotenv

from modular_rag.graph import build_graph
from modular_rag.index import build_vector_store


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Modular SELF-RAG com LangGraph")
    parser.add_argument("question", type=str, help="Pergunta de entrada")
    return parser.parse_args()


def run(question: str) -> dict:
    load_dotenv()

    corpus = [
        "Many US state names come from Native American languages, colonial languages, and historical figures.",
        "California was likely named after a fictional island from the Spanish novel Las Sergas de Esplandian.",
        "Texas derives from the Caddo word tejas, often interpreted as friends or allies.",
        "Several states were named to honor monarchs, such as Virginia for Queen Elizabeth I, the Virgin Queen.",
        "Some state names changed over time due to political and linguistic standardization.",
    ]

    vector_store = build_vector_store(corpus=corpus)
    app = build_graph(vector_store=vector_store)
    return app.invoke({"question": question})


def main() -> None:
    args = parse_args()
    result = run(args.question)

    print("\n=== Modular SELF-RAG ===")
    print(f"Pergunta: {result.get('question', '')}")
    print(f"Acionar retrieval: {result.get('should_retrieve', False)}")

    docs = result.get("retrieved_docs", [])
    if docs:
        print("\nPassagens recuperadas:")
        for i, doc in enumerate(docs, start=1):
            print(f"{i}. {doc}")

    print("\nResposta final:")
    print(result.get("final_answer", ""))

    citations = result.get("citations", [])
    if citations:
        print("\nCitação selecionada:")
        print(citations[0])


if __name__ == "__main__":
    main()

