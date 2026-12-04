"""Plan a bounded search query for each document in a comparison."""

import json
import logging
from pathlib import Path

from services.llm_service import LLMServiceError, generate_answer


logger = logging.getLogger(__name__)
MAX_PLANNED_DOCUMENTS = 8


def plan_comparison_queries(question: str, documents: list[dict]) -> dict[str, str]:
    """Return only validated queries for documents supplied by the caller."""
    if not 2 <= len(documents) <= MAX_PLANNED_DOCUMENTS:
        return {}
    numbered = {str(number): document for number, document in enumerate(documents, start=1)}
    clues = [
        {"number": number, "filename": document["filename"], "opening": document["opening"]}
        for number, document in numbered.items()
    ]
    template = (Path(__file__).resolve().parents[1] / "prompts" / "comparison_query_prompt.txt").read_text(
        encoding="utf-8"
    )
    prompt = template.format(question=question, document_clues=json.dumps(clues, ensure_ascii=False))
    try:
        output = generate_answer(prompt, operation="comparison_query", timeout_seconds=15, max_retries=0)
        output = output.strip()
        if output.startswith("```") and output.endswith("```"):
            output = "\n".join(output.splitlines()[1:-1])
        response = json.loads(output)
    except (LLMServiceError, json.JSONDecodeError) as error:
        logger.warning("comparison_query_plan_failed error_type=%s", type(error).__name__)
        return {}
    if not isinstance(response, dict):
        return {}
    queries = {}
    for number, document in numbered.items():
        value = response.get(number)
        if isinstance(value, str) and 3 <= len(value.strip()) <= 300:
            queries[document["document_id"]] = " ".join(value.split())
    return queries
