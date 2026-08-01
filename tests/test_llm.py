"""LLM stage contract: conversation handling and sentence chunking.

Sentence chunking is the seam that lets TTS start before generation finishes,
so it is worth testing properly even though the model behind it is a stub.
"""

from __future__ import annotations

import pytest

from thozhan.llm import (
    DEFAULT_SYSTEM_PROMPT,
    Conversation,
    LlamaCppLLM,
    as_async_iter,
    build_conversation,
    load_system_prompt,
    sentence_chunks,
    split_sentences,
)
from thozhan.stt import Transcript


class TestConversation:
    def test_system_prompt_leads_the_message_list(self) -> None:
        convo = Conversation()
        convo.add_user("vanakkam")
        messages = convo.to_prompt_messages()
        assert messages[0].role == "system"
        assert messages[1].content == "vanakkam"

    def test_history_is_trimmed_in_pairs(self) -> None:
        convo = Conversation(max_turns=4)
        for i in range(6):
            convo.add_user(f"u{i}")
            convo.add_assistant(f"a{i}")
        assert len(convo.messages) <= 4
        # Trimming in pairs keeps the history starting on a user turn.
        assert convo.messages[0].role == "user"


class TestSplitSentences:
    def test_splits_on_terminal_punctuation(self) -> None:
        chunks = list(split_sentences("Vanakkam da machan. Epdi iruken? Sollu!"))
        assert chunks == ["Vanakkam da machan.", "Epdi iruken?", "Sollu!"]

    def test_short_fragments_merge_forward(self) -> None:
        # "Sari." alone gives XTTS too little context for decent prosody.
        chunks = list(split_sentences("Sari. Naan meeting ku poren."))
        assert chunks == ["Sari. Naan meeting ku poren."]

    def test_trailing_text_without_punctuation_is_emitted(self) -> None:
        chunks = list(split_sentences("Vanakkam da machan. Innum ready illa"))
        assert chunks[-1] == "Innum ready illa"

    def test_empty_input_yields_nothing(self) -> None:
        assert list(split_sentences("")) == []


class TestSentenceChunks:
    @pytest.mark.asyncio
    async def test_regroups_tokens_into_sentences(self) -> None:
        tokens = ["Vanak", "kam ", "da ", "machan. ", "Epdi ", "iruken", "?"]
        chunks = [c async for c in sentence_chunks(as_async_iter(tokens))]
        assert chunks == ["Vanakkam da machan.", "Epdi iruken?"]

    @pytest.mark.asyncio
    async def test_final_fragment_is_flushed(self) -> None:
        tokens = ["Vanakkam da machan. ", "Innum ready illa"]
        chunks = [c async for c in sentence_chunks(as_async_iter(tokens))]
        assert chunks[-1] == "Innum ready illa"

    @pytest.mark.asyncio
    async def test_empty_stream_yields_nothing(self) -> None:
        assert [c async for c in sentence_chunks(as_async_iter([]))] == []

    @pytest.mark.asyncio
    async def test_concatenation_is_lossless(self) -> None:
        # Whatever the chunking does, no words may be dropped.
        tokens = ["Naan ", "meeting ", "ku ", "poren. ", "Apram ", "call ", "pannuren."]
        chunks = [c async for c in sentence_chunks(as_async_iter(tokens))]
        assert " ".join(chunks).split() == "".join(tokens).split()


class TestBuildConversation:
    def test_appends_the_user_turn(self) -> None:
        convo = build_conversation(Transcript(text="enna panra"))
        assert convo.messages[-1].content == "enna panra"

    def test_empty_transcript_is_rejected(self) -> None:
        with pytest.raises(ValueError):
            build_conversation(Transcript(text="  "))

    def test_existing_history_is_reused(self) -> None:
        convo = Conversation()
        convo.add_user("first")
        convo.add_assistant("reply")
        same = build_conversation(Transcript(text="second"), history=convo)
        assert same is convo
        assert len(same.messages) == 3


class TestSystemPrompt:
    def test_missing_file_falls_back_to_the_default(self, config) -> None:
        assert load_system_prompt(config.llm) == DEFAULT_SYSTEM_PROMPT

    def test_file_contents_win(self, config, tmp_path) -> None:
        path = tmp_path / "prompt.txt"
        path.write_text("Speak only in Tanglish.", encoding="utf-8")
        cfg = type(config.llm)(**{**vars_of(config.llm), "system_prompt_path": path})
        assert load_system_prompt(cfg) == "Speak only in Tanglish."


def vars_of(dc: object) -> dict:
    """Shallow field dict for a slots dataclass, which has no ``__dict__``."""
    from dataclasses import fields

    return {f.name: getattr(dc, f.name) for f in fields(dc)}


class TestStubs:
    def test_model_loading_raises(self, config) -> None:
        with pytest.raises(NotImplementedError):
            LlamaCppLLM(config.llm).load()

    @pytest.mark.asyncio
    async def test_generation_raises(self, config) -> None:
        with pytest.raises(NotImplementedError):
            async for _ in LlamaCppLLM(config.llm).stream(Conversation()):
                pass
