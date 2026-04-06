DECIDE_RETRIEVAL_PROMPT = """You are a retrieval controller.
Given a user request, decide if external factual retrieval is needed.
Answer with only one token: RETRIEVE or NO_RETRIEVE.

User request:
{question}
"""


GENERATE_WITH_DOC_PROMPT = """Answer the user question using the provided passage.
If the passage is not useful, still provide your best short attempt and mention uncertainty.

Question:
{question}

Passage:
{passage}
"""


DIRECT_ANSWER_PROMPT = """Answer the user request directly and concisely.
If this requires factual grounding that you do not have, say you are not sure.

User request:
{question}
"""


CRITIQUE_PROMPT = """You are a strict critic for factual QA quality.
Evaluate candidate answer according to:
- support by passage
- relevance to question
- clarity

Return only a single float score from 0.0 to 1.0.

Question:
{question}

Passage:
{passage}

Candidate answer:
{candidate}
"""

