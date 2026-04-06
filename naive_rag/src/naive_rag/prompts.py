REWRITE_PROMPT = """You are a query rewriter for retrieval-augmented QA.
Rewrite the user question into a concise search query that maximizes factual retrieval.
Return only the query, with no explanations.

Question: {question}
"""


READ_PROMPT = """You are a factual QA assistant.
Use the retrieved context to answer the user question.
If the context is insufficient, say you are not sure.
Be concise and factual.

Question:
{question}

Retrieved context:
{context}
"""

