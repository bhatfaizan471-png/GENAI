"""Automated unit and Streamlit AppTest suite for GENAI Assistant."""

from __future__ import annotations

import json
import os
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from src.llm_service import (
    PROVIDERS,
    ResponseMeta,
    build_langchain_messages,
    export_conversation_json,
    export_conversation_markdown,
    extract_reasoning_from_message,
    extract_text_from_content,
    resolve_api_key,
    stream_chat_response,
)


class _FakeChunk:
    def __init__(self, content: str, reasoning: str = "", usage: dict | None = None):
        self.content = content
        self.additional_kwargs = {"reasoning_content": reasoning} if reasoning else {}
        self.usage_metadata = usage


class _FakeLLM:
    def stream(self, messages):
        yield _FakeChunk("Hello ", reasoning="step 1 ")
        yield _FakeChunk(
            "world!",
            reasoning="step 2",
            usage={"input_tokens": 10, "output_tokens": 5},
        )

    def invoke(self, messages):
        return _FakeChunk(
            "Hello world!",
            reasoning="step 1 step 2",
            usage={"input_tokens": 10, "output_tokens": 5},
        )


class TestLLMService(unittest.TestCase):
    """Pure unit tests for src/llm_service.py."""

    def test_extract_text_from_content_variants(self) -> None:
        self.assertEqual(extract_text_from_content(None), "")
        self.assertEqual(extract_text_from_content("hello"), "hello")
        blocks = [
            {"type": "text", "text": "Part 1 "},
            {"type": "other", "content": "Part 2"},
            "!",
        ]
        self.assertEqual(extract_text_from_content(blocks), "Part 1 Part 2!")

    def test_extract_reasoning(self) -> None:
        msg = SimpleNamespace(additional_kwargs={"reasoning_content": "chain"})
        self.assertEqual(extract_reasoning_from_message(msg), "chain")
        self.assertEqual(extract_reasoning_from_message(SimpleNamespace()), "")

    def test_build_langchain_messages_normalizes_and_limits(self) -> None:
        raw = [
            {"role": "user", "content": "msg1"},
            {"role": "ai", "content": "ans1"},
            {"role": "user", "content": "msg2", "attachment_context": "<file>x</file>"},
            {"role": "assistant", "content": "ans2"},
        ]
        built = build_langchain_messages(raw, system_prompt="Be concise", max_turns=1)
        self.assertEqual(built[0], {"role": "system", "content": "Be concise"})
        self.assertEqual(len(built), 3)
        self.assertIn("<file>x</file>", built[1]["content"])
        self.assertEqual(built[2]["role"], "assistant")

    def test_stream_chat_response_collects_meta(self) -> None:
        meta = ResponseMeta(provider="Groq", model="openai/gpt-oss-120b")
        chunks = list(stream_chat_response(_FakeLLM(), [], meta))
        self.assertEqual("".join(chunks), "Hello world!")
        self.assertEqual(meta.reasoning, "step 1 step 2")
        self.assertEqual(meta.input_tokens, 10)
        self.assertEqual(meta.output_tokens, 5)

    def test_exports(self) -> None:
        msgs = [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello"}]
        md = export_conversation_markdown("Test Chat", msgs, "Groq", "m1")
        self.assertIn("# Test Chat", md)
        self.assertIn("### User", md)
        self.assertIn("### Assistant", md)

        raw_json = export_conversation_json("Test Chat", msgs, "Groq", "m1")
        parsed = json.loads(raw_json)
        self.assertEqual(parsed["title"], "Test Chat")
        self.assertEqual(len(parsed["messages"]), 2)

    def test_resolve_api_key_precedence(self) -> None:
        with patch.dict(os.environ, {"GROQ_API_KEY": "env-key"}, clear=False):
            key, source = resolve_api_key("GROQ_API_KEY", "session-key")
            self.assertEqual((key, source), ("session-key", "session"))

            key2, source2 = resolve_api_key("GROQ_API_KEY", "")
            self.assertEqual((key2, source2), ("env-key", "server"))


class TestStreamlitApp(unittest.TestCase):
    """Headless AppTest checks for streamlit_app.py and legacy entrypoint."""

    ROOT = Path(__file__).resolve().parent.parent
    APP_PATH = str(ROOT / "streamlit_app.py")
    LEGACY_APP_PATH = str(ROOT / "apps" / "1_qnaBot.py")

    def _clean_env(self):
        return {k: "" for k in (s.env_var for s in PROVIDERS.values())}

    def test_app_boots_without_keys(self) -> None:
        with patch.dict(os.environ, self._clean_env(), clear=False):
            at = AppTest.from_file(self.APP_PATH, default_timeout=15).run()
            self.assertFalse(at.exception)
            self.assertTrue(len(at.title) >= 1)
            self.assertIn("What can I help with?", at.title[0].value)

    def test_server_key_hides_api_key_prompts(self) -> None:
        with patch.dict(os.environ, {"GROQ_API_KEY": "server-key"}, clear=False):
            at = AppTest.from_file(self.APP_PATH, default_timeout=15).run()
            self.assertFalse(at.exception)
            sidebar_keys = [t.key for t in at.sidebar.text_input]
            self.assertNotIn("sidebar_key_Groq", sidebar_keys)

    def test_provider_and_persona_switching(self) -> None:
        with patch.dict(os.environ, self._clean_env(), clear=False):
            at = AppTest.from_file(self.APP_PATH, default_timeout=15).run()
            at.sidebar.selectbox(key="provider_select").select("Google Gemini").run()
            self.assertFalse(at.exception)
            self.assertEqual(at.session_state["provider"], "Google Gemini")
            self.assertEqual(
                at.session_state["model_name"],
                PROVIDERS["Google Gemini"].default_model,
            )

            at.sidebar.selectbox(key="persona_select").select("Code architect").run()
            self.assertFalse(at.exception)
            self.assertEqual(at.session_state["persona"], "Code architect")
            self.assertIn("senior software engineer", at.session_state["system_prompt"])

    def test_chat_submission_and_previous_chats_navigation(self) -> None:
        with (
            patch.dict(os.environ, {"GROQ_API_KEY": "test-key"}, clear=False),
            patch("src.llm_service.create_chat_model", return_value=_FakeLLM()),
        ):
            at = AppTest.from_file(self.APP_PATH, default_timeout=15).run()
            self.assertFalse(at.exception)

            first_id = at.session_state["active_chat_id"]
            at.sidebar.toggle(key="stream_toggle").set_value(False).run()
            at.chat_input[0].set_value("Hello assistant").run()
            self.assertFalse(at.exception)
            self.assertFalse(at.error)

            messages = at.session_state["conversations"][first_id]["messages"]
            self.assertEqual(len(messages), 2)
            self.assertEqual(messages[0]["content"], "Hello assistant")
            self.assertEqual(messages[1]["content"], "Hello world!")
            self.assertEqual(
                at.session_state["conversations"][first_id]["title"],
                "Hello assistant",
            )

            at.sidebar.button(key="new_chat_btn").click().run()
            self.assertFalse(at.exception)
            self.assertEqual(len(at.session_state["conversations"]), 2)
            second_id = at.session_state["active_chat_id"]
            self.assertNotEqual(first_id, second_id)
            self.assertEqual(at.session_state["conversations"][second_id]["messages"], [])

            # Switch back to the previous chat via the left sidebar list
            at.sidebar.button(key=f"chat_nav_{first_id}").click().run()
            self.assertFalse(at.exception)
            self.assertEqual(at.session_state["active_chat_id"], first_id)

    def test_legacy_entrypoint_boots(self) -> None:
        with patch.dict(os.environ, self._clean_env(), clear=False):
            at = AppTest.from_file(self.LEGACY_APP_PATH, default_timeout=15).run()
            self.assertFalse(at.exception)

    def test_session_key_entry_persists(self) -> None:
        with (
            patch.dict(os.environ, self._clean_env(), clear=False),
            patch("src.llm_service.create_chat_model", return_value=_FakeLLM()),
        ):
            at = AppTest.from_file(self.APP_PATH, default_timeout=15).run()
            at.sidebar.text_input(key="sidebar_key_Groq").set_value("gsk_test_123").run()
            self.assertFalse(at.exception)
            self.assertEqual(at.session_state["user_api_keys"]["Groq"], "gsk_test_123")

            at.sidebar.toggle(key="stream_toggle").set_value(False).run()
            at.chat_input[0].set_value("Ping").run()
            self.assertFalse(at.exception)
            self.assertFalse(at.warning)
            aid = at.session_state["active_chat_id"]
            self.assertEqual(len(at.session_state["conversations"][aid]["messages"]), 2)


if __name__ == "__main__":
    unittest.main()
