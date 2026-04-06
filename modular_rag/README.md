# modular_rag

Arquitetura em pasta isolada, alinhada ao artigo
["SELF-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection"](https://arxiv.org/abs/2310.11511),
utilizando `langchain` e `langgraph`.

## Como esta arquitetura espelha o SELF-RAG

No paper, o modelo:

1. decide **se precisa recuperar** conhecimento externo;
2. gera respostas condicionadas em passagens recuperadas;
3. realiza **auto-critica** para escolher/ajustar a melhor saida.

Este projeto implementa esses modulos explicitamente no grafo:

- `decide_retrieval`: roteamento adaptativo (on-demand retrieval);
- `retrieve`: busca vetorial de passagens;
- `generate_candidates`: gera uma resposta por passagem;
- `critique_and_select`: pontua candidatas e escolhe a melhor;
- `direct_answer`: caminho sem retrieval quando nao necessario.

## Estrutura

`src/modular_rag/`

- `state.py`: estado compartilhado do fluxo
- `prompts.py`: prompts de decisao, geracao e critica
- `index.py`: indice vetorial FAISS
- `nodes.py`: implementacao dos modulos
- `graph.py`: definicao do StateGraph com roteamento condicional
- `main.py`: CLI de execucao

## Instalacao

```bash
pip install -e .
```

Crie `.env` com base em `.env.example`:

```env
OPENAI_API_KEY=sua_chave
OPENAI_MODEL=gpt-4o-mini
OPENAI_EMBEDDING_MODEL=text-embedding-3-small
```

## Execucao

```bash
python -m modular_rag.main "How did US states get their names?"
```

## Observacao importante

SELF-RAG original depende de treinamento com *reflection tokens*. Aqui, a arquitetura reproduz o comportamento em **modo inferencial modular** (decisao + critica) via prompts, preservando os blocos principais do paper em um ambiente pratico com LangGraph.
