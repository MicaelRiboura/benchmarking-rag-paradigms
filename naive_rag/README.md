# naive_rag

Implementacao de referencia inspirada no artigo
["Query Rewriting for Retrieval-Augmented Large Language Models"](https://aclanthology.org/2023.emnlp-main.322/),
seguindo o fluxo **Rewrite -> Retrieve -> Read** com `langchain` e `langgraph`.

## Objetivo

Esta arquitetura separa o pipeline em tres passos:

1. **Rewrite**: reescreve a pergunta do usuario para uma consulta de busca mais eficaz.
2. **Retrieve**: recupera contextos usando a consulta reescrita.
3. **Read**: responde usando a pergunta original + contextos recuperados.

O artigo tambem discute uma variante treinavel do rewriter. Neste projeto, o rewriter padrao eh por prompt (zero-shot/few-shot), e existe uma interface para plugar um rewriter treinado externamente.

## Estrutura

`src/naive_rag/`

- `state.py`: estado compartilhado do grafo.
- `prompts.py`: prompts dos passos de rewrite e read.
- `retrieval.py`: adaptador de recuperacao (mock e extensivel para web/vector store).
- `nodes.py`: nos de processamento.
- `graph.py`: definicao do `StateGraph`.
- `main.py`: execucao por linha de comando.

## Configuracao

1. Crie e ative um ambiente virtual Python.
2. Instale dependencias:

```bash
pip install -e .
```

3. Configure variaveis de ambiente em `.env`:

```env
OPENAI_API_KEY=sua_chave
OPENAI_MODEL=gpt-4o-mini
```

## Execucao

```bash
python -m naive_rag.main "What profession does Nicholas Ray and Elia Kazan have in common?"
```

## Como alinhar mais ao artigo

- Trocar `SimpleRetriever` por um recuperador real (web search API ou vector DB).
- Adicionar few-shot de rewrite baseado no dominio.
- Registrar recompensa de resposta e treinar um rewriter pequeno (T5/Flan) fora deste runtime.
- Plugar o rewriter treinado via interface `RewriterProtocol`.
