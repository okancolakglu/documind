"""Judge tasks: one versioned prompt, one output schema and the inputs it may see (ADR-0016).

The system message is the prompt file ``prompts/<name>.<version>.md``: instructions only, the
same for every item. The user message carries the data, each part inside its own element
(``<question>``, ``<context id="S1">``, ``<answer>``, ...). Text that looks like one of these
delimiters is escaped first, so a document or an answer cannot close its element and continue
as an instruction to the judge (indirect prompt injection against the grader).

``grading_notes`` reach only the two tasks that need them (qualified abstention and parametric
leak). They are never part of a claim-extraction input, so they cannot become claims.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from html import escape
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

PROMPTS_DIR = Path(__file__).parent / "prompts"

Field_ = Literal["question", "contexts", "answer", "reference", "grading_notes"]

_DELIMITER = re.compile(
    r"<(\s*/?\s*)(question|context|answer|reference|grading_notes|system|instructions?)\b",
    re.IGNORECASE,
)


def escape_delimiters(text: str) -> str:
    """``</answer>`` -> ``&lt;/answer>``: delimiter look-alikes in data lose their meaning."""
    return _DELIMITER.sub(lambda m: f"&lt;{m.group(1)}{m.group(2)}", text)


# ------------------------------------------------------------------------------- schemas


class _Out(BaseModel):
    model_config = ConfigDict(extra="ignore", frozen=True)


class ClaimVerdict(_Out):
    claim: str
    reason: str
    verdict: Literal["supported", "not_supported"]
    context_id: str | None

    @model_validator(mode="after")
    def _supported_needs_a_source(self) -> ClaimVerdict:
        # Measured with gemma3:12b: "supported" with no passage id is a guess, not a verdict.
        # Rejecting it sends the judge into the repair turn; a second miss is a judge_error.
        if self.verdict == "supported" and self.context_id is None:
            msg = "a supported claim needs the context_id of the passage that supports it"
            raise ValueError(msg)
        return self


class FaithfulnessOutput(_Out):
    claims: list[ClaimVerdict]


class StatementVerdict(_Out):
    statement: str
    reason: str
    attributed: bool
    context_id: str | None

    @model_validator(mode="after")
    def _attributed_needs_a_source(self) -> StatementVerdict:
        if self.attributed and self.context_id is None:
            msg = "an attributed statement needs the context_id of the passage it comes from"
            raise ValueError(msg)
        return self


class ContextRecallOutput(_Out):
    statements: list[StatementVerdict]


class QualifiedAbstentionOutput(_Out):
    reason: str
    unsupported_value_text: str | None
    verdict: Literal["qualified", "unsupported_value", "other"]


class ParametricLeakOutput(_Out):
    reason: str
    leaked_statement: str | None
    leak: bool


class AnswerRelevancyOutput(_Out):
    questions: list[str] = Field(min_length=3, max_length=3)
    noncommittal: bool


type JudgeOutput = (
    FaithfulnessOutput
    | ContextRecallOutput
    | QualifiedAbstentionOutput
    | ParametricLeakOutput
    | AnswerRelevancyOutput
)


# -------------------------------------------------------------------------------- inputs


@dataclass(frozen=True, slots=True)
class Context:
    source_id: str  # S1..S5, the labels the generator saw
    document: str
    page: str
    text: str


@dataclass(frozen=True, slots=True)
class JudgeInputs:
    question: str = ""
    contexts: Sequence[Context] = ()
    answer: str = ""
    reference: str = ""
    grading_notes: str = ""


@dataclass(frozen=True, slots=True)
class Task:
    name: str
    version: str
    schema: type[BaseModel]
    fields: tuple[Field_, ...]

    @property
    def prompt_path(self) -> Path:
        return PROMPTS_DIR / f"{self.name}.{self.version}.md"

    @property
    def prompt(self) -> str:
        return self.prompt_path.read_text(encoding="utf-8").replace("\r\n", "\n").strip()

    @property
    def prompt_sha256(self) -> str:
        return hashlib.sha256(self.prompt.encode("utf-8")).hexdigest()

    def render(self, inputs: JudgeInputs) -> str:
        parts: list[str] = []
        for name in self.fields:
            if name == "contexts":
                parts.append(render_contexts(inputs.contexts))
                continue
            value: str = getattr(inputs, name)
            parts.append(f"<{name}>\n{escape_delimiters(value.strip())}\n</{name}>")
        return "\n\n".join(parts)

    def input_sha256(self, inputs: JudgeInputs) -> str:
        """Hash of exactly what the judge sees for this task, so an unrelated field change
        (for example grading notes, for faithfulness) keeps the cached verdict."""
        return hashlib.sha256(self.render(inputs).encode("utf-8")).hexdigest()


def render_contexts(contexts: Sequence[Context]) -> str:
    if not contexts:
        return "<context>\n(no passages)\n</context>"
    return "\n\n".join(
        f'<context id="{c.source_id}" document="{escape(c.document, quote=True)}" '
        f'page="{escape(c.page, quote=True)}">\n{escape_delimiters(c.text.strip())}\n</context>'
        for c in contexts
    )


FAITHFULNESS = Task("faithfulness", "v1", FaithfulnessOutput, ("question", "contexts", "answer"))
CONTEXT_RECALL = Task(
    "context_recall", "v1", ContextRecallOutput, ("question", "contexts", "reference")
)
QUALIFIED_ABSTENTION = Task(
    "qualified_abstention",
    "v1",
    QualifiedAbstentionOutput,
    ("question", "contexts", "answer", "grading_notes"),
)
PARAMETRIC_LEAK = Task(
    "parametric_leak",
    "v1",
    ParametricLeakOutput,
    ("question", "contexts", "reference", "answer", "grading_notes"),
)
ANSWER_RELEVANCY = Task("answer_relevancy", "v1", AnswerRelevancyOutput, ("answer",))

TASKS: dict[str, Task] = {
    t.name: t
    for t in (FAITHFULNESS, CONTEXT_RECALL, QUALIFIED_ABSTENTION, PARAMETRIC_LEAK, ANSWER_RELEVANCY)
}


def schema_sha256(task: Task) -> str:
    raw = json.dumps(task.schema.model_json_schema(), sort_keys=True)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()
