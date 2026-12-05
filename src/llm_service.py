"""Multi-provider LLM service, key resolution, and chat helpers."""

from __future__ import annotations

import json
import os
import time
from collections.abc import Generator, Mapping
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

load_dotenv(dotenv_path=Path(__file__).resolve().parent.parent / ".env")


@dataclass(frozen=True)
class ProviderSpec:
    """Configuration metadata for an LLM provider."""

    name: str
    env_var: str
    default_model: str
    models: tuple[str, ...]
    supports_base_url: bool = False
    docs_url: str = ""


PROVIDERS: dict[str, ProviderSpec] = {
    "Groq": ProviderSpec(
        name="Groq",
        env_var="GROQ_API_KEY",
        default_model="openai/gpt-oss-120b",
        models=(
            "openai/gpt-oss-120b",
            "llama-3.3-70b-versatile",
            "llama-3.1-8b-instant",
            "qwen/qwen3-32b",
        ),
        docs_url="https://console.groq.com/keys",
    ),
    "Google Gemini": ProviderSpec(
        name="Google Gemini",
        env_var="GOOGLE_API_KEY",
        default_model="gemini-2.5-flash",
        models=(
            "gemini-2.5-flash",
            "gemini-2.5-pro",
            "gemini-2.0-flash",
        ),
        docs_url="https://aistudio.google.com/apikey",
    ),
    "OpenAI": ProviderSpec(
        name="OpenAI",
        env_var="OPENAI_API_KEY",
        default_model="gpt-4o-mini",
        models=(
            "gpt-4o-mini",
            "gpt-4o",
            "o4-mini",
        ),
        supports_base_url=True,
        docs_url="https://platform.openai.com/api-keys",
    ),
    "Anthropic": ProviderSpec(
        name="Anthropic",
        env_var="ANTHROPIC_API_KEY",
        default_model="claude-sonnet-4-5",
        models=(
            "claude-sonnet-4-5",
            "claude-3-5-haiku-latest",
        ),
        docs_url="https://console.anthropic.com/settings/keys",
    ),
}


PERSONAS: dict[str, str] = {
    "General assistant": (
        "You are a helpful, clear, and accurate AI assistant. "
        "Format answers cleanly with Markdown when helpful."
    ),
    "Code architect": (
        "You are a senior software engineer. Give concise, production-quality code, "
        "highlight edge cases, and explain key design trade-offs clearly."
    ),
    "Study tutor": (
        "You are a patient tutor. Explain concepts step-by-step from first principles, "
        "use concrete examples, and check understanding."
    ),
    "Concise brief": (
        "Answer directly in crisp bullet points and short paragraphs. "
        "Avoid filler and lead with the key takeaway."
    ),
    "Custom": "",
}


SUGGESTION_PROMPTS: dict[str, str] = {
    ":blue[:material/lightbulb:] Explain prompt chaining": (
        "Explain prompt chaining in GenAI with a simple real-world example."
    ),
    ":green[:material/code:] Build a FastAPI endpoint": (
        "Write a clean Python FastAPI starter with healthcheck and Pydantic validation."
    ),
    ":violet[:material/compare:] Compare LLM providers": (
        "Compare Groq, Gemini, OpenAI, and Claude on speed, cost, and best use cases."
    ),
    ":orange[:material/rocket_launch:] Deployment checklist": (
        "Give me a concise checklist to take a prototype AI app to production safely."
    ),
}


@dataclass
class ResponseMeta:
    """Metadata collected during an LLM generation."""

    provider: str
    model: str
    latency_s: float = 0.0
    reasoning: str = ""
    input_tokens: int | None = None
    output_tokens: int | None = None


@dataclass
class ChatAttachment:
    """Text attachment extracted from an uploaded file."""

    name: str
    size_bytes: int
    content: str
    truncated: bool = False


def _read_st_secret(key: str) -> str:
    """Safely read a key from Streamlit secrets without raising if missing."""
    try:
        import streamlit as st

        secrets = st.secrets
        for candidate in (key, key.lower()):
            if candidate in secrets:
                return str(secrets[candidate]).strip()
        for section_name in ("api_keys", "secrets"):
            if section_name in secrets and isinstance(secrets[section_name], Mapping):
                nested = secrets[section_name]
                for candidate in (key, key.lower()):
                    if candidate in nested:
                        return str(nested[candidate]).strip()
    except Exception:
        return ""
    return ""


def resolve_api_key(env_var: str, user_override: str = "") -> tuple[str, str]:
    """Resolve an API key and return (key_value, source_label)."""
    if user_override and user_override.strip():
        return user_override.strip(), "session"

    env_val = os.getenv(env_var, "").strip()
    if env_val:
        return env_val, "server"

    secret_val = _read_st_secret(env_var)
    if secret_val:
        return secret_val, "secrets"

    return "", "missing"


def detect_default_provider(user_keys: Mapping[str, str] | None = None) -> str:
    """Pick the first provider with a configured key, defaulting to Groq."""
    overrides = user_keys or {}
    for name, spec in PROVIDERS.items():
        key_val, _ = resolve_api_key(spec.env_var, overrides.get(name, ""))
        if key_val:
            return name
    return "Groq"


def get_configured_providers() -> list[str]:
    """Return provider names that have a server/environment key configured."""
    configured = [
        name for name, spec in PROVIDERS.items() if resolve_api_key(spec.env_var)[0]
    ]
    return configured or ["Groq"]


def extract_text_from_content(content: Any) -> str:
    """Normalize LangChain message/chunk content (str or list of content blocks)."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, Mapping):
                if item.get("type") == "text" and "text" in item:
                    parts.append(str(item["text"]))
                elif "content" in item:
                    parts.append(str(item["content"]))
        return "".join(parts)
    return str(content)


def extract_reasoning_from_message(msg: Any) -> str:
    """Extract optional reasoning/thinking text from a LangChain message or chunk."""
    kwargs = getattr(msg, "additional_kwargs", None) or {}
    if isinstance(kwargs, Mapping):
        for field_name in ("reasoning_content", "reasoning", "thinking"):
            val = kwargs.get(field_name)
            if isinstance(val, str) and val:
                return val
    return ""


def read_uploaded_attachment(
    uploaded_file: Any,
    max_chars: int = 24000,
) -> ChatAttachment:
    """Decode an uploaded text/code file safely with a character cap."""
    raw = uploaded_file.getvalue()
    size_bytes = len(raw)
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        text = raw.decode("latin-1", errors="replace")

    truncated = len(text) > max_chars
    if truncated:
        text = text[:max_chars] + "\n... [truncated]"

    return ChatAttachment(
        name=getattr(uploaded_file, "name", "attachment.txt"),
        size_bytes=size_bytes,
        content=text,
        truncated=truncated,
    )


def build_langchain_messages(
    messages: list[dict[str, Any]],
    system_prompt: str = "",
    max_turns: int = 12,
) -> list[dict[str, str]]:
    """Build sanitized role/content message list for LangChain chat models."""
    history = messages[-(max_turns * 2) :] if max_turns > 0 else messages
    payload: list[dict[str, str]] = []

    if system_prompt and system_prompt.strip():
        payload.append({"role": "system", "content": system_prompt.strip()})

    for msg in history:
        role = msg.get("role", "user")
        if role == "ai":
            role = "assistant"
        if role not in ("user", "assistant", "system"):
            continue

        content = str(msg.get("content", ""))
        attachment_text = msg.get("attachment_context", "")
        if attachment_text:
            content = f"{content}\n\n{attachment_text}".strip()

        if content:
            payload.append({"role": role, "content": content})

    return payload


def create_chat_model(
    provider: str,
    model_name: str,
    api_key: str,
    temperature: float = 0.7,
    max_tokens: int = 2048,
    base_url: str = "",
) -> Any:
    """Instantiate the selected LangChain chat model lazily."""
    if not api_key:
        spec = PROVIDERS[provider]
        raise ValueError(
            f"Missing API key for {provider}. Set {spec.env_var} or add a session key."
        )

    if provider == "Groq":
        from langchain_groq import ChatGroq

        return ChatGroq(
            model=model_name,
            api_key=api_key,
            temperature=temperature,
            max_tokens=max_tokens,
        )

    if provider == "Google Gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(
            model=model_name,
            google_api_key=api_key,
            temperature=temperature,
            max_output_tokens=max_tokens,
        )

    if provider == "OpenAI":
        from langchain_openai import ChatOpenAI

        kwargs: dict[str, Any] = {
            "model": model_name,
            "api_key": api_key,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if base_url and base_url.strip():
            kwargs["base_url"] = base_url.strip()
        return ChatOpenAI(**kwargs)

    if provider == "Anthropic":
        from langchain_anthropic import ChatAnthropic

        return ChatAnthropic(
            model=model_name,
            api_key=api_key,
            temperature=temperature,
            max_tokens=max_tokens,
        )

    raise ValueError(f"Unsupported provider: {provider}")


def stream_chat_response(
    llm: Any,
    lc_messages: list[dict[str, str]],
    meta: ResponseMeta,
) -> Generator[str, None, None]:
    """Stream text tokens from a LangChain model while populating ResponseMeta."""
    started = time.perf_counter()
    reasoning_parts: list[str] = []

    try:
        for chunk in llm.stream(lc_messages):
            reasoning = extract_reasoning_from_message(chunk)
            if reasoning:
                reasoning_parts.append(reasoning)

            usage = getattr(chunk, "usage_metadata", None)
            if isinstance(usage, Mapping):
                if usage.get("input_tokens") is not None:
                    meta.input_tokens = int(usage["input_tokens"])
                if usage.get("output_tokens") is not None:
                    meta.output_tokens = int(usage["output_tokens"])

            text = extract_text_from_content(getattr(chunk, "content", ""))
            if text:
                yield text
    finally:
        meta.latency_s = round(time.perf_counter() - started, 2)
        meta.reasoning = "".join(reasoning_parts).strip()


def invoke_chat_response(
    llm: Any,
    lc_messages: list[dict[str, str]],
    meta: ResponseMeta,
) -> str:
    """Invoke a LangChain model synchronously and populate ResponseMeta."""
    started = time.perf_counter()
    res = llm.invoke(lc_messages)
    meta.latency_s = round(time.perf_counter() - started, 2)
    meta.reasoning = extract_reasoning_from_message(res).strip()

    usage = getattr(res, "usage_metadata", None)
    if isinstance(usage, Mapping):
        if usage.get("input_tokens") is not None:
            meta.input_tokens = int(usage["input_tokens"])
        if usage.get("output_tokens") is not None:
            meta.output_tokens = int(usage["output_tokens"])

    return extract_text_from_content(getattr(res, "content", ""))


def export_conversation_markdown(
    title: str,
    messages: list[dict[str, Any]],
    provider: str,
    model_name: str,
) -> str:
    """Format a conversation thread as clean Markdown for download."""
    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    lines = [
        f"# {title}",
        "",
        f"- **Provider:** {provider}",
        f"- **Model:** `{model_name}`",
        f"- **Exported:** {timestamp}",
        "",
        "---",
        "",
    ]
    for msg in messages:
        role_label = "User" if msg.get("role") == "user" else "Assistant"
        lines.append(f"### {role_label}")
        lines.append("")
        lines.append(str(msg.get("content", "")))
        lines.append("")
    return "\n".join(lines)


def export_conversation_json(
    title: str,
    messages: list[dict[str, Any]],
    provider: str,
    model_name: str,
) -> str:
    """Serialize a conversation thread as indented JSON."""
    payload = {
        "title": title,
        "provider": provider,
        "model": model_name,
        "exported_at": datetime.now(timezone.utc).isoformat(),
        "messages": [
            {
                "role": m.get("role"),
                "content": m.get("content"),
                "meta": m.get("meta"),
            }
            for m in messages
        ],
    }
    return json.dumps(payload, indent=2)
