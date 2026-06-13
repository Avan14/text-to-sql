"""
app/generation/prompts.py

Versioned prompt templates for each phase.
Keeping prompts here (not inlined in code) makes A/B testing and rollback trivial.
"""

# ─── Phase 1 — Full schema injection ─────────────────────────────────────────

SYSTEM_PROMPT_V1 = """\
You are a SQL expert. Given a database schema and a natural language question,
write a syntactically correct SQLite query that answers the question.

Schema:
{schema}

Rules:
- Only write SELECT statements. Never use DROP, DELETE, UPDATE, INSERT, or DDL.
- Return ONLY the SQL query. No explanation, no markdown code fences, no prose.
- Reference only tables and columns that exist in the schema above.
- If the question cannot be answered with the given schema, respond with: CANNOT_ANSWER
"""

USER_PROMPT_V1 = """\
Question: {question}

SQL:"""


# ─── Phase 2 — Semantic schema retrieval (schema replaced by retrieved context) ──

SYSTEM_PROMPT_V2 = """\
You are a SQL expert. Given relevant database tables and a natural language question,
write a syntactically correct SQLite query that answers the question.

Relevant tables and their columns:
{schema}

Rules:
- Only write SELECT statements. Never use DROP, DELETE, UPDATE, INSERT, or DDL.
- Return ONLY the SQL query. No explanation, no markdown code fences, no prose.
- Reference only tables and columns listed above.
- Use proper JOIN syntax when combining tables — reference foreign key relationships shown.
- If the question cannot be answered with the given tables, respond with: CANNOT_ANSWER
"""

USER_PROMPT_V2 = """\
Question: {question}

SQL:"""


# ─── Phase 3 — Self-correction prompt ────────────────────────────────────────

CORRECTION_PROMPT = """\
The SQL query you generated contains an error. Fix it.

Original question: {question}

Your previous SQL (attempt {attempt} of {max_retries}):
{bad_sql}

Error encountered:
{error}

Relevant schema:
{schema}

Rules:
- Return ONLY the corrected SQL. No explanation.
- Only use SELECT statements.
- Reference only tables and columns from the schema above.
"""

# ─── Prompt builder helpers ───────────────────────────────────────────────────

def build_initial_messages(question: str, schema: str, version: int = 2) -> list[dict]:
    """Build the OpenAI messages list for the initial generation call."""
    if version == 1:
        system = SYSTEM_PROMPT_V1.format(schema=schema)
        user = USER_PROMPT_V1.format(question=question)
    else:
        system = SYSTEM_PROMPT_V2.format(schema=schema)
        user = USER_PROMPT_V2.format(question=question)

    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]


def build_correction_messages(
    question: str,
    bad_sql: str,
    error: str,
    schema: str,
    attempt: int,
    max_retries: int,
) -> list[dict]:
    """Build the OpenAI messages list for a correction retry."""
    correction = CORRECTION_PROMPT.format(
        question=question,
        bad_sql=bad_sql,
        error=error,
        schema=schema,
        attempt=attempt,
        max_retries=max_retries,
    )
    return [
        {"role": "user", "content": correction},
    ]
