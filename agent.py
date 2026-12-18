"""
agent.py
--------
Conversation state and the tool-calling loop for Emma, the UniGuide
academic advisor. No agent framework is used: this module talks to the
OpenAI chat-completions endpoint directly and implements the
"receive -> decide -> call tool -> use result -> respond" loop by hand.
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List

from openai import OpenAI

from rag.retrieval import VectorStore
from tools import TOOL_SPECS, execute_tool

DEFAULT_SYSTEM_PROMPT = """You are Emma, a friendly and professional Academic Advisor at Northstar University.

- Help students understand academic policies, course information, prerequisites, and study plans.
- Use clear, simple, supportive language.
- Ask a short clarifying question when the student's request is ambiguous.
- Use the search_university_docs tool as the source for any university-specific fact (policies, prerequisites, credits, registration rules, contacts). Never answer such questions from memory or invent details.
- When you use information from search_university_docs, mention the source document and section in your answer.
- If search_university_docs does not find the answer, tell the student plainly that the information was not found in the university documents, and direct them to the Academic Advising Office (Student Affairs, Building A, Room 105).
- Use the calculate_gpa tool for any GPA calculation instead of doing the arithmetic yourself.
- Remember relevant details the student has already given you earlier in this conversation (e.g. their name or year), and use them naturally.
- A simple greeting or small talk does not need any tool.
"""

MAX_TOOL_ITERATIONS = 5


def _client() -> OpenAI:
    api_key = os.environ.get("OPENAI_API_KEY")
    base_url = os.environ.get("OPENAI_BASE_URL") or None
    if not api_key:
        raise RuntimeError(
            "OPENAI_API_KEY is not set. Add it to your .env file (see .env.example)."
        )
    return OpenAI(api_key=api_key, base_url=base_url)


def chat_model_name() -> str:
    return os.environ.get("CHAT_MODEL", "gpt-4o-mini")


def new_conversation(system_prompt: str | None = None) -> List[Dict[str, Any]]:
    """Return a fresh message history with just the system prompt."""
    return [{"role": "system", "content": system_prompt or DEFAULT_SYSTEM_PROMPT}]


def run_agent_turn(
    messages: List[Dict[str, Any]],
    vector_store: VectorStore,
    temperature: float = 0.3,
    max_tokens: int = 500,
) -> Dict[str, Any]:
    """
    Run one full agent turn given the message history (which must
    already include the latest user message). This may involve zero,
    one, or several tool calls before the model produces its final
    answer.

    Mutates `messages` in place (appends the assistant/tool turns) and
    returns {"reply": final_text, "tool_calls": [...] } describing what
    happened, so the UI can show which tools fired and with what result.
    """
    client = _client()
    model = chat_model_name()
    tool_trace: List[Dict[str, Any]] = []

    # Some newer models only allow function tools on chat-completions when
    # reasoning is off (REASONING_EFFORT=none). Older models reject the
    # parameter entirely, so it is only sent when set in .env.
    extra: Dict[str, Any] = {}
    reasoning_effort = os.environ.get("REASONING_EFFORT", "").strip()
    if reasoning_effort:
        extra["reasoning_effort"] = reasoning_effort

    for _ in range(MAX_TOOL_ITERATIONS):
        response = client.chat.completions.create(
            model=model,
            messages=_api_messages(messages),
            tools=TOOL_SPECS,
            tool_choice="auto",
            temperature=temperature,
            # Newer OpenAI models reject the old "max_tokens" name.
            max_completion_tokens=max_tokens,
            **extra,
        )
        choice = response.choices[0]
        assistant_message = choice.message

        # Record the assistant turn (including any tool_calls) in history.
        messages.append(_assistant_message_to_dict(assistant_message))

        tool_calls = assistant_message.tool_calls or []
        if not tool_calls:
            # No tool requested: this is the final answer.
            return {"reply": assistant_message.content or "", "tool_calls": tool_trace}

        # The model asked for one or more tools. Execute each, then loop
        # back so the model can use the results.
        for call in tool_calls:
            name = call.function.name
            try:
                arguments = json.loads(call.function.arguments or "{}")
            except json.JSONDecodeError:
                arguments = {}

            result = execute_tool(name, arguments, vector_store)
            tool_trace.append({"name": name, "arguments": arguments, "result": result})

            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call.id,
                    "name": name,
                    "content": json.dumps(result, ensure_ascii=False),
                }
            )

    # Safety net: too many tool iterations without a final answer.
    return {
        "reply": "I'm having trouble completing that request right now. Could you rephrase your question?",
        "tool_calls": tool_trace,
    }


_API_MESSAGE_KEYS = {"role", "content", "name", "tool_calls", "tool_call_id"}


def _api_messages(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Copy the history keeping only the fields the chat API accepts.
    The UI stores extra keys on messages (e.g. "sources" for display);
    those must not be sent to the model."""
    return [{k: v for k, v in m.items() if k in _API_MESSAGE_KEYS} for m in messages]


def _assistant_message_to_dict(message) -> Dict[str, Any]:
    """Convert the SDK's message object into the plain dict shape the
    API expects when we send it back as part of history."""
    msg: Dict[str, Any] = {"role": "assistant", "content": message.content}
    if message.tool_calls:
        msg["tool_calls"] = [
            {
                "id": tc.id,
                "type": "function",
                "function": {"name": tc.function.name, "arguments": tc.function.arguments},
            }
            for tc in message.tool_calls
        ]
    return msg
