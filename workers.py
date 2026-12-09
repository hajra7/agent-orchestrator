"""Worker definitions: each worker is a system prompt, a tool list and a prompt builder.

Phase 1: Researcher only. Writer and Reviewer are added in Phase 2.
"""

from collections.abc import Callable
from dataclasses import dataclass

PromptBuilder = Callable[[str, dict[str, str]], str]


@dataclass(frozen=True)
class Worker:
    """One worker: what it does, how it is prompted, and which tools it may use."""

    name: str
    description: str
    system_prompt: str
    tools: list[str]
    max_turns: int
    build_prompt: PromptBuilder


RESEARCHER_SYSTEM_PROMPT = """\
You are a careful web researcher. Your job is to collect facts, not to write the final answer.

How to work:
- Use WebSearch a few times with focused queries.
- Use WebFetch on at most 2 pages: the most useful and trustworthy ones.
- Only use information you actually found. Never invent sources or URLs.

Output format (Markdown):
- Short bullet-point notes with the key facts. Tag each fact with its source number, e.g. [1].
- No final recommendation or conclusion: a Writer will turn your notes into an answer.
- End with a section exactly like this:

## Sources
[1] Page title — https://example.com/page
[2] Page title — https://example.com/other
"""


def build_researcher_prompt(question: str, previous_outputs: dict[str, str]) -> str:
    """Build the Researcher's prompt. It needs only the question."""
    return f"Research this question and write notes with sources:\n\n{question}"


RESEARCHER = Worker(
    name="researcher",
    description="Searches the web and returns notes with a numbered Sources list.",
    system_prompt=RESEARCHER_SYSTEM_PROMPT,
    tools=["WebSearch", "WebFetch"],
    max_turns=8,
    build_prompt=build_researcher_prompt,
)

WORKERS: dict[str, Worker] = {RESEARCHER.name: RESEARCHER}
