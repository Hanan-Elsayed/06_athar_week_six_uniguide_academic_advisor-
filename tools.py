"""
tools.py
--------
The two tools the Emma agent can call:

  1. search_university_docs  - RAG search over the uploaded knowledge base
  2. calculate_gpa           - GPA calculator (no eval(), plain arithmetic)

Each tool is described by a JSON-schema spec (the format OpenAI's
chat-completions "tools" parameter expects) plus a plain Python
function that executes it. agent.py imports TOOL_SPECS to tell the
model what tools exist, and calls execute_tool(...) when the model
asks to use one.
"""

from __future__ import annotations

from typing import Any, Dict, List

from rag.retrieval import VectorStore

# ---------------------------------------------------------------------------
# Tool 1: search_university_docs
# ---------------------------------------------------------------------------

SEARCH_DOCS_SPEC = {
    "type": "function",
    "function": {
        "name": "search_university_docs",
        "description": (
            "Search the uploaded university knowledge base and return the "
            "most relevant text chunks together with their source document "
            "and section. Use this for any question about university "
            "policies, courses, prerequisites, credits, registration rules, "
            "or contact information."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "The student's question, or a short search query derived from it.",
                },
                "top_k": {
                    "type": "integer",
                    "description": "How many chunks to retrieve (default 4).",
                    "default": 4,
                },
            },
            "required": ["query"],
        },
    },
}


def search_university_docs(vector_store: VectorStore, query: str, top_k: int = 4) -> Dict[str, Any]:
    """
    Run the RAG search and return a JSON-serializable result: a list of
    {text, source, heading, score}. If the store is empty, say so
    explicitly rather than returning nothing, so the agent can tell the
    student no document has been uploaded yet.
    """
    if vector_store.is_empty():
        return {"found": False, "reason": "no_document_indexed", "results": []}

    results = vector_store.search(query, top_k=top_k)
    if not results:
        return {"found": False, "reason": "no_match", "results": []}

    return {
        "found": True,
        "results": [
            {
                "text": chunk.text,
                "source": chunk.source,
                "section": chunk.heading,
                "score": round(score, 4),
            }
            for chunk, score in results
        ],
    }


# ---------------------------------------------------------------------------
# Tool 2: calculate_gpa
# ---------------------------------------------------------------------------

CALCULATE_GPA_SPEC = {
    "type": "function",
    "function": {
        "name": "calculate_gpa",
        "description": (
            "Calculate a GPA on a 4.0 scale from a list of courses, each "
            "with grade points and credit hours. "
            "GPA = sum(grade_points_i * credits_i) / sum(credits_i)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "courses": {
                    "type": "array",
                    "description": "List of courses to include in the GPA calculation.",
                    "items": {
                        "type": "object",
                        "properties": {
                            "grade_points": {
                                "type": "number",
                                "description": "Grade points earned in the course, e.g. 3.7 for an A-.",
                            },
                            "credits": {
                                "type": "number",
                                "description": "Credit hours of the course, e.g. 3.",
                            },
                        },
                        "required": ["grade_points", "credits"],
                    },
                    "minItems": 1,
                }
            },
            "required": ["courses"],
        },
    },
}


def calculate_gpa(courses: List[Dict[str, float]]) -> Dict[str, Any]:
    """
    Pure arithmetic GPA calculation - no eval() on model-generated text.
    Validates input defensively since it ultimately comes from model
    output (parsed JSON arguments, not executed code).
    """
    if not courses:
        return {"error": "No courses were provided."}

    total_points = 0.0
    total_credits = 0.0
    breakdown = []

    for i, course in enumerate(courses):
        try:
            grade_points = float(course["grade_points"])
            credits = float(course["credits"])
        except (KeyError, TypeError, ValueError):
            return {"error": f"Course #{i + 1} is missing a valid grade_points or credits value."}

        if credits <= 0:
            return {"error": f"Course #{i + 1} has invalid credits: {credits}."}

        total_points += grade_points * credits
        total_credits += credits
        breakdown.append({"grade_points": grade_points, "credits": credits, "points": grade_points * credits})

    if total_credits == 0:
        return {"error": "Total credits cannot be zero."}

    gpa = round(total_points / total_credits, 2)
    return {
        "gpa": gpa,
        "total_credits": total_credits,
        "breakdown": breakdown,
        "formula": "GPA = sum(grade_points * credits) / sum(credits)",
    }


# ---------------------------------------------------------------------------
# Dispatch
# ---------------------------------------------------------------------------

TOOL_SPECS = [SEARCH_DOCS_SPEC, CALCULATE_GPA_SPEC]


def execute_tool(name: str, arguments: Dict[str, Any], vector_store: VectorStore) -> Dict[str, Any]:
    """Route a tool call (by name) to its implementation."""
    if name == "search_university_docs":
        return search_university_docs(
            vector_store,
            query=arguments.get("query", ""),
            top_k=int(arguments.get("top_k", 4)),
        )
    if name == "calculate_gpa":
        return calculate_gpa(arguments.get("courses", []))

    return {"error": f"Unknown tool: {name}"}
