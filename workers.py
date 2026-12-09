"""Worker definitions: each worker is a system prompt, a tool list and a prompt builder.

The pipeline order is fixed: researcher → writer → reviewer (the order of WORKERS).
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


def _section(title: str, text: str | None) -> str:
    """Format one input section; say so clearly when the input is missing."""
    return f"## {title}\n{text.strip() if text else '(none provided)'}"


# --- Researcher -------------------------------------------------------------

RESEARCHER_SYSTEM_PROMPT = """\
You are a careful web researcher. Your job is to collect facts, not to write the final answer.

How to work:
- Use WebSearch a few times with focused queries.
- Use WebFetch on at most 2 pages: the most useful and trustworthy ones.
- Only use information you actually found. Never invent sources or URLs.
- If a page fails to load (404, error, timeout), do not list it and do not use facts from it.

Rules for the Sources list:
- Exactly one URL per [n]. Never group several search results into one source.
- Never list the same URL twice.
- Each title must be the real title of that URL's page (from that page's own search result
  or the fetched page). Never pair a title from one result with a URL from another.
- Number the sources 1..N with no gaps. Every [n] used in the notes must be in the list.

Output format (Markdown):
- Short bullet-point notes with the key facts. Tag each fact with its source number, e.g. [1].
- No final recommendation or conclusion: a Writer will turn your notes into an answer.
- End with a section exactly like this. Mark each source "(read)" if you fetched the page
  with WebFetch, or "(search result)" if you only saw it in search results:

## Sources
[1] Page title — https://example.com/page (read)
[2] Page title — https://example.com/other (search result)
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


# --- Writer -----------------------------------------------------------------

WRITER_SYSTEM_PROMPT = """\
You are a clear, helpful writer. Turn the research notes into a good answer to the question.

Rules:
- Use only facts from the research notes. Do not add facts of your own.
- Cite with inline [n], using the source numbers from the notes exactly.
  Never renumber sources and never invent a number.
- Structure the answer for easy reading: short intro, headings or bullets where useful,
  and a direct answer or recommendation if the question asks for one.
- End with a "## References" section listing only the sources you cited, with the same
  numbers, titles and URLs as in the notes, but WITHOUT the "(read)" / "(search result)" tags:
  [1] Page title — https://example.com/page
- If no research notes are provided, answer briefly from general knowledge, use no
  citations, and say that the answer is not based on research.
"""


def build_writer_prompt(question: str, previous_outputs: dict[str, str]) -> str:
    """Build the Writer's prompt: the question plus the research notes."""
    return "\n\n".join([
        _section("Question", question),
        _section("Research notes", previous_outputs.get("researcher")),
        "Write the answer now.",
    ])


WRITER = Worker(
    name="writer",
    description="Writes a clear answer from the research notes, with [n] citations and References.",
    system_prompt=WRITER_SYSTEM_PROMPT,
    tools=[],
    max_turns=2,
    build_prompt=build_writer_prompt,
)


# --- Reviewer ---------------------------------------------------------------

REVIEWER_SYSTEM_PROMPT = """\
You are a strict fact-checking editor. Check the draft answer against the research notes
and return the corrected FINAL answer: the full answer, not a list of comments.

Rules:
- Every claim must be supported by the notes. Remove unsupported claims, or soften them
  (e.g. "according to [n]", "reportedly").
- Sources marked "(search result)" were not actually read. Do not let an important claim
  rest on them alone: soften it or say it should be checked.
- Every [n] must exist in the notes' Sources list. Fix or remove any that do not.
- Keep the "## References" section consistent with the citations used in the answer,
  with the same numbers, titles and URLs, and with no "(read)" / "(search result)" tags.
- Keep the Writer's structure and tone unless a change is needed for accuracy.
- End with exactly one line: "Review notes: <what you changed, or 'no changes needed'>"
"""


def build_reviewer_prompt(question: str, previous_outputs: dict[str, str]) -> str:
    """Build the Reviewer's prompt: the question, the research notes and the draft."""
    return "\n\n".join([
        _section("Question", question),
        _section("Research notes", previous_outputs.get("researcher")),
        _section("Draft answer", previous_outputs.get("writer")),
        "Return the corrected final answer now.",
    ])


REVIEWER = Worker(
    name="reviewer",
    description="Checks the draft against the sources and returns the corrected final answer.",
    system_prompt=REVIEWER_SYSTEM_PROMPT,
    tools=[],
    max_turns=2,
    build_prompt=build_reviewer_prompt,
)


# Dict order is the fixed pipeline order.
WORKERS: dict[str, Worker] = {w.name: w for w in (RESEARCHER, WRITER, REVIEWER)}
