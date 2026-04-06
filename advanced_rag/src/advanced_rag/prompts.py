HYDE_PROMPT = """You are generating a hypothetical relevant document for dense retrieval.
Given a user query, write a concise passage that likely answers or discusses it.
The passage can be approximate but should be semantically aligned with relevant documents.

Query:
{question}
"""


ANSWER_PROMPT = """You are a factual assistant.
Use the retrieved context to answer the question.
If context is insufficient, explicitly say you are not sure.
Keep the answer concise.

Question:
{question}

Retrieved context:
{context}
"""

