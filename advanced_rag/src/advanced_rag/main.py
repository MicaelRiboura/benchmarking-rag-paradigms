import argparse

from dotenv import load_dotenv

from advanced_rag.graph import build_graph
from advanced_rag.index import build_vector_store


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Arquitetura HyDE + RAG com LangGraph")
    parser.add_argument("question", type=str, help="Pergunta de entrada")
    return parser.parse_args()


def run(question: str) -> dict:
    load_dotenv()

    corpus = [
        "COVID-19 increased anxiety and depression globally due to isolation, uncertainty, grief and financial stress.",
        "Mental health services saw a rise in demand during the pandemic, with telehealth becoming more common.",
        "Public health reports indicate worsening stress levels among healthcare workers during COVID-19 peaks.",
        "Protective factors include social support, routine, exercise and access to psychological care.",
        "Vaccination campaigns reduced severe disease burden but did not immediately eliminate mental health challenges.",
    ]

    vector_store = build_vector_store(corpus=corpus)
    app = build_graph(vector_store=vector_store)
    return app.invoke({"question": question})


def main() -> None:
    args = parse_args()
    result = run(args.question)

    print("\n=== HyDE + RAG ===")
    print(f"Pergunta: {result.get('question', '')}")
    print(f"\nDocumento hipotetico (HyDE):\n{result.get('hypothetical_document', '')}")
    print("\nDocumentos recuperados:")
    for index, doc in enumerate(result.get("retrieved_docs", []), start=1):
        print(f"{index}. {doc}")
    print(f"\nResposta final:\n{result.get('final_answer', '')}")


if __name__ == "__main__":
    main()

