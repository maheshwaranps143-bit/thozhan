"""Language model: transcript in, streamed Tanglish reply out.

Llama 3.1 8B Instruct via llama.cpp, quantised to GGUF. The stage streams
tokens rather than returning a finished string, because the TTS stage can start
synthesising the first sentence while the model is still writing the second.
That overlap is where most of the perceived latency saving lives.

Two contracts matter here:

* :meth:`LanguageModel.stream` yields raw token text.
* :func:`sentence_chunks` groups that stream into speakable units.

Do not let the LLM stage know about audio, and do not let the TTS stage know
about tokens. The sentence chunker is the seam between them.
"""

from __future__ import annotations

import asyncio
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator, Iterable, Iterator
from dataclasses import dataclass, field
from typing import Literal

from thozhan.config import LLMConfig
from thozhan.stt import Transcript

Role = Literal["system", "user", "assistant"]

SENTENCE_END = frozenset(".!?।\n")
"""Characters that close a speakable chunk. U+0964 (danda) shows up in
Tamil-script output from some tokenizers."""

DEFAULT_SYSTEM_PROMPT = """\
You are Thozhan, a friendly assistant who speaks Tanglish — natural Tamil-English \
code-mixed speech, the way people actually talk in Chennai. Write in Latin script. \
Use Tamil for the sentence frame and English for technical or borrowed words, \
exactly as a bilingual speaker would. Do not translate to pure English or pure \
Tamil. Keep replies to two or three short sentences: they are going to be spoken \
aloud, not read.\
"""


@dataclass(slots=True)
class Message:
    """One turn in the conversation.

    Attributes:
        role: Who produced the turn.
        content: The turn text.
    """

    role: Role
    content: str


@dataclass(slots=True)
class Conversation:
    """Rolling chat history with a token budget.

    llama.cpp will happily accept a prompt that overflows ``n_ctx`` and then
    silently truncate from the wrong end, so history trimming is done here.

    Attributes:
        system_prompt: Persona prompt, always kept as the first message.
        messages: User/assistant turns, oldest first.
        max_turns: How many turns to retain before dropping from the front.
    """

    system_prompt: str = DEFAULT_SYSTEM_PROMPT
    messages: list[Message] = field(default_factory=list)
    max_turns: int = 12

    def add_user(self, text: str) -> None:
        """Append a user turn and trim history if needed."""
        self.messages.append(Message("user", text))
        self._trim()

    def add_assistant(self, text: str) -> None:
        """Append an assistant turn and trim history if needed."""
        self.messages.append(Message("assistant", text))
        self._trim()

    def _trim(self) -> None:
        """Drop the oldest turns, keeping the count at or below ``max_turns``.

        Turns are dropped in pairs so the history never starts on an assistant
        turn, which confuses instruct-tuned models.
        """
        while len(self.messages) > self.max_turns:
            del self.messages[:2]

    def to_prompt_messages(self) -> list[Message]:
        """Full message list including the system prompt."""
        return [Message("system", self.system_prompt), *self.messages]


@dataclass(slots=True)
class GenerationResult:
    """Summary of one completed generation, for latency accounting.

    Attributes:
        text: The full reply.
        prompt_tokens: Tokens in the prompt, including history.
        completion_tokens: Tokens generated.
        time_to_first_token_s: Prompt-eval latency. This is the number that
            determines how quickly the avatar starts speaking.
        total_s: Wall-clock time for the whole generation.
        stop_reason: ``"stop"``, ``"length"``, or ``"cancelled"``.
    """

    text: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    time_to_first_token_s: float = 0.0
    total_s: float = 0.0
    stop_reason: str = "stop"

    @property
    def tokens_per_second(self) -> float:
        """Decode throughput, excluding prompt evaluation."""
        decode_s = self.total_s - self.time_to_first_token_s
        if decode_s <= 0 or self.completion_tokens == 0:
            return 0.0
        return self.completion_tokens / decode_s


class LanguageModel(ABC):
    """Contract every LLM backend must satisfy."""

    @abstractmethod
    def load(self) -> None:
        """Load weights and warm the context. Blocking; call once at startup."""
        raise NotImplementedError

    @abstractmethod
    def stream(self, conversation: Conversation) -> AsyncIterator[str]:
        """Generate a reply, yielding token text as it is produced.

        Args:
            conversation: History to condition on. The caller is responsible for
                appending the assistant turn once the stream completes.

        Yields:
            Token strings. Concatenating everything yielded gives the full
            reply; individual chunks are not sentence- or even word-aligned.
        """
        raise NotImplementedError

    async def complete(self, conversation: Conversation) -> str:
        """Convenience wrapper that drains :meth:`stream` into one string.

        Args:
            conversation: History to condition on.

        Returns:
            The complete reply text.
        """
        parts: list[str] = []
        async for token in self.stream(conversation):
            parts.append(token)
        return "".join(parts)

    def unload(self) -> None:
        """Free model memory. Default is a no-op."""
        return None


class LlamaCppLLM(LanguageModel):
    """Llama 3.1 8B Instruct via ``llama-cpp-python``.

    Generation holds the GIL inside native code, so the async surface pumps a
    synchronous generator on a worker thread and hands chunks back through a
    queue. Yielding straight from ``asyncio.to_thread`` is not possible for a
    generator, hence the plumbing in :meth:`stream`.
    """

    def __init__(self, config: LLMConfig, device: str = "cuda") -> None:
        """Configure the backend. Weights are loaded by :meth:`load`.

        Args:
            config: Model path and sampling settings.
            device: ``"cuda"`` or ``"cpu"``. On ``"cpu"``, ``n_gpu_layers`` is
                forced to 0 regardless of config.
        """
        self.config = config
        self.device = device
        self._llm: object | None = None

    def load(self) -> None:
        """Load the GGUF and offload layers to the GPU.

        Raises:
            NotImplementedError: Always, for now.
        """
        # TODO: self._llm = llama_cpp.Llama(
        #     model_path=str(self.config.model_path),
        #     n_ctx=self.config.n_ctx,
        #     n_gpu_layers=0 if self.device == "cpu" else self.config.n_gpu_layers,
        #     verbose=False,
        # )
        # TODO: run a one-token warmup generation here. The first call after
        # load pays CUDA graph capture cost and skews the first latency sample.
        raise NotImplementedError("llama.cpp model loading is not implemented yet")

    async def stream(self, conversation: Conversation) -> AsyncIterator[str]:
        """Stream a reply token by token.

        Args:
            conversation: History to condition on.

        Yields:
            Token strings.

        Raises:
            NotImplementedError: Always, for now.
        """
        # TODO: build the prompt with the Llama 3.1 chat template. Use
        # create_chat_completion(stream=True) so llama.cpp applies the template
        # from the GGUF metadata rather than hand-rolling <|start_header_id|>
        # markers here.
        # TODO: run the blocking generator on a worker thread, pushing chunks to
        # an asyncio.Queue via loop.call_soon_threadsafe, and yield from the
        # queue. Propagate cancellation so a barge-in stops generation instead
        # of leaking a thread.
        raise NotImplementedError("llama.cpp generation is not implemented yet")
        yield  # pragma: no cover - marks this as an async generator

    def _build_prompt(self, conversation: Conversation) -> list[dict[str, str]]:
        """Convert a :class:`Conversation` into llama.cpp chat-completion form.

        Args:
            conversation: History including the system prompt.

        Returns:
            A list of ``{"role": ..., "content": ...}`` dicts.
        """
        return [
            {"role": m.role, "content": m.content}
            for m in conversation.to_prompt_messages()
        ]


def load_system_prompt(config: LLMConfig) -> str:
    """Read the persona prompt from disk, falling back to the built-in default.

    Args:
        config: Config holding ``system_prompt_path``.

    Returns:
        The prompt text. Returns :data:`DEFAULT_SYSTEM_PROMPT` when no file is
        configured or the configured file does not exist — a missing prompt file
        should not stop the assistant from starting.
    """
    path = config.system_prompt_path
    if path is None or not path.is_file():
        return DEFAULT_SYSTEM_PROMPT
    return path.read_text(encoding="utf-8").strip() or DEFAULT_SYSTEM_PROMPT


def split_sentences(text: str, min_chars: int = 12) -> Iterator[str]:
    """Split text into speakable chunks on sentence-ending punctuation.

    Args:
        text: Text to split.
        min_chars: Chunks shorter than this are merged into the next one.
            XTTS-v2 produces noticeably worse prosody on very short inputs, so
            "Sari." is better spoken as part of the following sentence.

    Yields:
        Non-empty, stripped chunks.
    """
    buffer: list[str] = []
    for char in text:
        buffer.append(char)
        if char in SENTENCE_END:
            chunk = "".join(buffer).strip()
            if len(chunk) >= min_chars:
                yield chunk
                buffer = []
    tail = "".join(buffer).strip()
    if tail:
        yield tail


async def sentence_chunks(
    tokens: AsyncIterator[str], min_chars: int = 12
) -> AsyncIterator[str]:
    """Regroup a token stream into speakable sentences.

    This is the seam between the LLM and TTS stages: it lets synthesis start on
    sentence one while the model is still generating sentence two.

    Args:
        tokens: Token stream from :meth:`LanguageModel.stream`.
        min_chars: Minimum chunk length, as in :func:`split_sentences`.

    Yields:
        Sentence-ish chunks, in order. The final chunk is emitted when the token
        stream ends, even if it has no terminal punctuation.
    """
    buffer = ""
    async for token in tokens:
        buffer += token
        if any(char in SENTENCE_END for char in token):
            emitted = list(split_sentences(buffer, min_chars=min_chars))
            # Hold back the trailing fragment; it may still grow.
            if emitted and not buffer.rstrip().endswith(tuple(SENTENCE_END)):
                buffer = emitted.pop()
            else:
                buffer = ""
            for chunk in emitted:
                yield chunk
    if buffer.strip():
        yield buffer.strip()


def build_conversation(
    transcript: Transcript,
    history: Conversation | None = None,
    system_prompt: str | None = None,
) -> Conversation:
    """Fold a new transcript into the running conversation.

    Args:
        transcript: The user's latest utterance.
        history: Existing conversation, or None to start a new one.
        system_prompt: Persona prompt for a new conversation. Ignored when
            ``history`` is supplied.

    Returns:
        The conversation, with the user turn appended.

    Raises:
        ValueError: If the transcript is empty. Callers should check
            :meth:`Transcript.is_empty` first and skip the turn instead.
    """
    if transcript.is_empty():
        raise ValueError("refusing to build a conversation from an empty transcript")
    conversation = history or Conversation(
        system_prompt=system_prompt or DEFAULT_SYSTEM_PROMPT
    )
    conversation.add_user(transcript.text)
    return conversation


async def as_async_iter(items: Iterable[str]) -> AsyncIterator[str]:
    """Wrap a plain iterable as an async iterator.

    Useful for driving :func:`sentence_chunks` in tests without a real model.

    Args:
        items: Strings to yield.

    Yields:
        Each item in order.
    """
    for item in items:
        yield item
        await asyncio.sleep(0)
