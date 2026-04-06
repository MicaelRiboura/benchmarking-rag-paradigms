# advanced_rag

Arquitetura alinhada ao artigo
["Precise Zero-Shot Dense Retrieval without Relevance Labels"](https://aclanthology.org/2023.acl-long.99/),
implementando o fluxo **HyDE + RAG** com `langchain` e `langgraph`.

## Mapeamento para o paper (HyDE)

O paper propoe:

1. gerar um **documento hipotetico** a partir da query (LLM instrucional),
2. transformar esse documento em embedding (encoder contrastivo),
3. recuperar documentos reais por similaridade vetorial.

Neste projeto:

- `generate_hypothetical_doc`: gera o pseudo-documento (HyDE)
- `retrieve_with_hyde`: embeda o pseudo-documento e busca no vetor
- `answer_with_context`: etapa de leitura final para uso em RAG

## Estrutura

`src/advanced_rag/`

- `state.py`: estado compartilhado do grafo
- `prompts.py`: prompts de HyDE e resposta
- `index.py`: construcao de indice vetorial FAISS
- `nodes.py`: nos do LangGraph
- `graph.py`: composicao do fluxo
- `main.py`: CLI para execucao

## Configuracao

1. Criar e ativar um ambiente virtual.
2. Instalar dependencias:

```bash
pip install -e .
```

3. Criar `.env` a partir de `.env.example`:

```env
OPENAI_API_KEY=sua_chave
OPENAI_MODEL=gpt-4o-mini
OPENAI_EMBEDDING_MODEL=text-embedding-3-small
```

## Execucao

```bash
python -m advanced_rag.main "How has the COVID-19 pandemic impacted mental health?"
```

## Observacoes

- O paper usa encoder contrastivo nao supervisionado (ex.: Contriever). Aqui o encoder foi adaptado para embeddings do OpenAI via LangChain para facilitar reproducao.
- Para maior fidelidade experimental, substitua o embedding model por um encoder contrastivo compativel e mantenha o mesmo fluxo do grafo.
