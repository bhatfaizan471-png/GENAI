"""GENAI Assistant — ChatGPT-style multi-provider chat UI with custom folk-art theme."""

from __future__ import annotations

import base64
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

import streamlit as st

from src.llm_service import (
    PERSONAS,
    PROVIDERS,
    SUGGESTION_PROMPTS,
    ResponseMeta,
    build_langchain_messages,
    create_chat_model,
    detect_default_provider,
    export_conversation_json,
    export_conversation_markdown,
    invoke_chat_response,
    read_uploaded_attachment,
    resolve_api_key,
    stream_chat_response,
)

st.set_page_config(
    page_title="GENAI Chat",
    page_icon=":material/auto_awesome:",
    layout="centered",
    initial_sidebar_state="expanded",
)

ROOT_DIR = Path(__file__).resolve().parent
BG_IMAGE_PATH = ROOT_DIR / "assets" / "background.jpg"

SUPPORTED_FILE_TYPES = [
    "txt",
    "md",
    "py",
    "js",
    "ts",
    "json",
    "csv",
    "yaml",
    "yml",
    "sql",
    "html",
    "css",
]


@st.cache_data(show_spinner=False)
def _load_background_data_uri() -> str:
    """Load and base64-encode the background artwork once."""
    if not BG_IMAGE_PATH.exists():
        return ""
    encoded = base64.b64encode(BG_IMAGE_PATH.read_bytes()).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"


def inject_chatgpt_theme() -> None:
    """Apply the artwork background with frosted-parchment cards for readability."""
    bg_uri = _load_background_data_uri()
    bg_rule = (
        f"""
        background-image:
            linear-gradient(rgba(246, 236, 217, 0.34), rgba(246, 236, 217, 0.34)),
            url("{bg_uri}");
        background-size: cover;
        background-position: center center;
        background-attachment: fixed;
        """
        if bg_uri
        else "background-color: #F5E9D3;"
    )

    st.html(
        f"""
        <style>
        .stApp {{
            {bg_rule}
        }}

        [data-testid="stHeader"] {{
            background: rgba(245, 233, 211, 0.72);
            backdrop-filter: blur(8px);
            border-bottom: 1px solid rgba(107, 36, 24, 0.12);
        }}

        [data-testid="stSidebar"] {{
            background: rgba(244, 231, 207, 0.96);
            border-right: 1px solid rgba(107, 36, 24, 0.16);
        }}

        [data-testid="stBottom"],
        [data-testid="stBottom"] > div {{
            background: transparent !important;
        }}

        [data-testid="stChatInput"] {{
            background: rgba(255, 250, 241, 0.97) !important;
            border: 1px solid rgba(107, 36, 24, 0.28) !important;
            border-radius: 18px !important;
            box-shadow: 0 8px 28px rgba(35, 20, 14, 0.14);
        }}

        .st-key-top_bar,
        .st-key-welcome_card,
        .st-key-missing_key_card {{
            background: rgba(255, 250, 241, 0.92);
            backdrop-filter: blur(10px);
            border: 1px solid rgba(107, 36, 24, 0.18);
            border-radius: 16px;
            box-shadow: 0 6px 22px rgba(35, 20, 14, 0.08);
        }}

        [data-testid="stChatMessage"] {{
            background: rgba(255, 251, 244, 0.93);
            backdrop-filter: blur(10px);
            border: 1px solid rgba(107, 36, 24, 0.16);
            border-radius: 16px;
            padding: 0.9rem 1.15rem;
            margin-bottom: 0.75rem;
            box-shadow: 0 4px 16px rgba(35, 20, 14, 0.08);
        }}

        [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {{
            background: rgba(239, 222, 193, 0.95);
            border-color: rgba(107, 36, 24, 0.28);
        }}

        .st-key-chat_list button {{
            justify-content: flex-start !important;
            text-align: left !important;
        }}

        @media (max-width: 640px) {{
            [data-testid="stChatMessage"] {{
                padding: 0.75rem 0.9rem;
                border-radius: 14px;
            }}
        }}
        </style>
        """
    )


def _new_conversation(title: str = "New chat") -> dict[str, Any]:
    return {
        "title": title,
        "messages": [],
        "created_at": datetime.now().strftime("%H:%M"),
    }


def init_session_state() -> None:
    """Initialize per-session state once."""
    if "conversations" not in st.session_state:
        first_id = uuid.uuid4().hex[:8]
        st.session_state.conversations = {first_id: _new_conversation()}
        st.session_state.active_chat_id = first_id

    if "user_api_keys" not in st.session_state:
        st.session_state.user_api_keys = {}

    if "provider" not in st.session_state:
        st.session_state.provider = detect_default_provider(
            st.session_state.user_api_keys
        )

    if "model_name" not in st.session_state:
        st.session_state.model_name = PROVIDERS[st.session_state.provider].default_model

    st.session_state.setdefault("custom_base_url", "")
    st.session_state.setdefault("persona", "General assistant")
    st.session_state.setdefault("system_prompt", PERSONAS["General assistant"])
    st.session_state.setdefault("system_prompt_input", PERSONAS["General assistant"])
    st.session_state.setdefault("temperature", 0.7)
    st.session_state.setdefault("max_tokens", 2048)
    st.session_state.setdefault("max_turns", 12)
    st.session_state.setdefault("stream_enabled", True)
    st.session_state.setdefault("pending_prompt", None)


def _create_and_select_chat() -> None:
    new_id = uuid.uuid4().hex[:8]
    st.session_state.conversations[new_id] = _new_conversation()
    st.session_state.active_chat_id = new_id
    st.session_state.pending_prompt = None


def _delete_active_chat() -> None:
    conversations = st.session_state.conversations
    active_id = st.session_state.active_chat_id
    if len(conversations) <= 1:
        conversations[active_id] = _new_conversation()
        return

    conversations.pop(active_id, None)
    st.session_state.active_chat_id = list(conversations.keys())[-1]
    st.session_state.pending_prompt = None


def _summarize_title(text: str) -> str:
    clean = " ".join(text.strip().split())
    if not clean:
        return "File chat"
    return clean if len(clean) <= 32 else f"{clean[:29]}..."


def _format_meta_caption(meta: dict[str, Any] | None) -> str:
    if not meta:
        return ""
    parts = [f"{meta.get('provider', '')} · `{meta.get('model', '')}`"]
    if meta.get("latency_s"):
        parts.append(f"{meta['latency_s']}s")
    in_tok = meta.get("input_tokens")
    out_tok = meta.get("output_tokens")
    if in_tok is not None and out_tok is not None:
        parts.append(f"{in_tok + out_tok} tokens")
    return " · ".join(p for p in parts if p)


@st.dialog("Configure API key")
def open_api_key_dialog() -> None:
    """Fallback modal when no server key is configured in Streamlit Secrets."""
    provider_names = list(PROVIDERS.keys())
    selected_provider = st.selectbox(
        "Provider",
        provider_names,
        index=provider_names.index(st.session_state.provider),
        key="dialog_provider",
    )
    spec = PROVIDERS[selected_provider]
    existing = st.session_state.user_api_keys.get(selected_provider, "")
    entered_key = st.text_input(
        f"{selected_provider} API key ({spec.env_var})",
        value=existing,
        type="password",
        placeholder="Paste your API key...",
        help="Stored only in your current browser session memory.",
    )
    if spec.docs_url:
        st.caption(f"Get a key from [{selected_provider}]({spec.docs_url}).")

    with st.container(horizontal=True, horizontal_alignment="right"):
        if st.button("Cancel", key="dialog_cancel"):
            st.rerun()
        if st.button("Save key", type="primary", icon=":material/key:", key="dialog_save"):
            key_widget_id = f"sidebar_key_{selected_provider}"
            if entered_key.strip():
                cleaned = entered_key.strip()
                st.session_state.user_api_keys[selected_provider] = cleaned
                st.session_state[key_widget_id] = cleaned
                st.session_state.provider = selected_provider
                st.session_state.model_name = spec.default_model
                st.session_state.model_select = spec.default_model
                st.toast(f"{selected_provider} key saved for this session.")
            else:
                st.session_state.user_api_keys.pop(selected_provider, None)
                st.session_state[key_widget_id] = ""
            st.rerun()


def render_sidebar(active_chat: dict[str, Any]) -> tuple[str, str]:
    """Render ChatGPT-style left sidebar: New chat on top, Previous chats below."""
    with st.sidebar:
        if st.button(
            "New chat",
            icon=":material/edit_square:",
            type="primary",
            width="stretch",
            key="new_chat_btn",
        ):
            _create_and_select_chat()
            st.rerun()

        st.space("small")
        st.caption("Previous chats")

        chat_ids = list(reversed(list(st.session_state.conversations.keys())))
        with st.container(key="chat_list", height=260, border=False):
            for cid in chat_ids:
                chat = st.session_state.conversations[cid]
                is_active = cid == st.session_state.active_chat_id
                label = chat["title"] or "New chat"
                if st.button(
                    label,
                    icon=":material/chat_bubble:" if is_active else ":material/chat:",
                    type="primary" if is_active else "secondary",
                    width="stretch",
                    key=f"chat_nav_{cid}",
                ):
                    if not is_active:
                        st.session_state.active_chat_id = cid
                        st.rerun()

        with st.container(horizontal=True):
            if st.button(
                "Clear",
                icon=":material/mop:",
                disabled=not active_chat["messages"],
                width="stretch",
                key="clear_chat_sidebar_btn",
            ):
                active_chat["messages"] = []
                active_chat["title"] = "New chat"
                st.rerun()

            if st.button(
                "Delete",
                icon=":material/delete:",
                disabled=len(st.session_state.conversations) <= 1 and not active_chat["messages"],
                width="stretch",
                key="delete_chat_sidebar_btn",
            ):
                _delete_active_chat()
                st.rerun()

        st.space("small")

        with st.expander("Model & settings", icon=":material/tune:", expanded=False):
            provider_names = list(PROVIDERS.keys())
            chosen_provider = st.selectbox(
                "Provider",
                options=provider_names,
                index=provider_names.index(st.session_state.provider),
                key="provider_select",
            )
            if chosen_provider != st.session_state.provider:
                st.session_state.provider = chosen_provider
                default_model = PROVIDERS[chosen_provider].default_model
                st.session_state.model_name = default_model
                st.session_state.model_select = default_model

            spec = PROVIDERS[st.session_state.provider]
            model_options = list(spec.models)
            if st.session_state.model_name not in model_options:
                model_options.insert(0, st.session_state.model_name)

            chosen_model = st.selectbox(
                "Model",
                options=model_options,
                index=model_options.index(st.session_state.model_name),
                accept_new_options=True,
                key="model_select",
            )
            if chosen_model:
                st.session_state.model_name = chosen_model

            persona_names = list(PERSONAS.keys())
            chosen_persona = st.selectbox(
                "Persona",
                options=persona_names,
                index=persona_names.index(st.session_state.persona),
                key="persona_select",
            )
            if chosen_persona != st.session_state.persona:
                st.session_state.persona = chosen_persona
                if chosen_persona != "Custom":
                    st.session_state.system_prompt = PERSONAS[chosen_persona]
                    st.session_state.system_prompt_input = PERSONAS[chosen_persona]

            st.session_state.system_prompt = st.text_area(
                "System prompt",
                height=84,
                placeholder="Define how the assistant should behave...",
                key="system_prompt_input",
            )
            st.session_state.temperature = st.slider(
                "Temperature",
                min_value=0.0,
                max_value=1.5,
                value=0.7,
                step=0.1,
                key="temp_slider",
            )
            st.session_state.max_tokens = st.slider(
                "Max output tokens",
                min_value=256,
                max_value=8192,
                value=2048,
                step=256,
                key="max_tokens_slider",
            )
            st.session_state.max_turns = st.slider(
                "Context turns",
                min_value=2,
                max_value=30,
                value=12,
                step=2,
                key="turns_slider",
            )
            st.session_state.stream_enabled = st.toggle(
                "Stream responses",
                value=True,
                key="stream_toggle",
            )

            _, detected_source = resolve_api_key(
                spec.env_var,
                st.session_state.user_api_keys.get(st.session_state.provider, ""),
            )
            if detected_source in ("missing", "session"):
                key_widget_id = f"sidebar_key_{st.session_state.provider}"
                st.session_state.setdefault(
                    key_widget_id,
                    st.session_state.user_api_keys.get(st.session_state.provider, ""),
                )
                session_key = st.text_input(
                    f"{spec.env_var} (session key)",
                    type="password",
                    placeholder="Paste key...",
                    key=key_widget_id,
                )
                if session_key.strip():
                    st.session_state.user_api_keys[st.session_state.provider] = session_key.strip()
                else:
                    st.session_state.user_api_keys.pop(st.session_state.provider, None)

            if spec.supports_base_url:
                st.session_state.custom_base_url = st.text_input(
                    "Custom base URL (optional)",
                    placeholder="https://api.openai.com/v1",
                    key="base_url_input",
                )

    spec = PROVIDERS[st.session_state.provider]
    return resolve_api_key(
        spec.env_var,
        st.session_state.user_api_keys.get(st.session_state.provider, ""),
    )


def render_header(active_chat: dict[str, Any], key_source: str) -> None:
    """Render a compact ChatGPT-style top bar."""
    with st.container(key="top_bar", border=True):
        with st.container(
            horizontal=True,
            horizontal_alignment="distribute",
            vertical_alignment="center",
        ):
            st.markdown(
                f"**GENAI** &nbsp;·&nbsp; `{st.session_state.model_name}`"
            )

            with st.container(horizontal=True, vertical_alignment="center"):
                st.badge(
                    st.session_state.persona,
                    icon=":material/auto_awesome:",
                    color="violet",
                )
                if active_chat["messages"]:
                    with st.popover("Export", icon=":material/download:"):
                        md_data = export_conversation_markdown(
                            active_chat["title"],
                            active_chat["messages"],
                            st.session_state.provider,
                            st.session_state.model_name,
                        )
                        json_data = export_conversation_json(
                            active_chat["title"],
                            active_chat["messages"],
                            st.session_state.provider,
                            st.session_state.model_name,
                        )
                        slug = active_chat["title"].lower().replace(" ", "_")[:24] or "chat"
                        st.download_button(
                            "Download Markdown",
                            data=md_data,
                            file_name=f"{slug}.md",
                            mime="text/markdown",
                            icon=":material/description:",
                            width="stretch",
                        )
                        st.download_button(
                            "Download JSON",
                            data=json_data,
                            file_name=f"{slug}.json",
                            mime="application/json",
                            icon=":material/data_object:",
                            width="stretch",
                        )

    if key_source == "missing":
        with st.container(key="missing_key_card", border=True):
            with st.container(horizontal=True, vertical_alignment="center"):
                st.markdown(
                    f"Server key `{PROVIDERS[st.session_state.provider].env_var}` is not set in deployment **Secrets** yet."
                )
                if st.button(
                    "Enter key",
                    type="primary",
                    icon=":material/key:",
                    key="inline_add_key_btn",
                ):
                    open_api_key_dialog()


def render_empty_state() -> None:
    """Render ChatGPT-style centered welcome prompt and starter chips."""
    st.space("medium")
    with st.container(key="welcome_card", border=True):
        st.title("What can I help with?", text_alignment="center")
        st.caption(
            f"Ready with {st.session_state.provider} ({st.session_state.model_name}) · Attach code or text files below.",
            text_alignment="center",
        )
        st.space("small")
        selected_pill = st.pills(
            "Try asking",
            options=list(SUGGESTION_PROMPTS.keys()),
            label_visibility="collapsed",
            key="starter_pills",
        )
        if selected_pill:
            st.session_state.pending_prompt = SUGGESTION_PROMPTS[selected_pill]
            st.rerun()


def render_messages(active_chat: dict[str, Any]) -> None:
    """Render conversation history in crisp readable cards."""
    messages = active_chat["messages"]
    chat_id = st.session_state.active_chat_id
    last_idx = len(messages) - 1

    for idx, msg in enumerate(messages):
        role = "user" if msg.get("role") == "user" else "assistant"
        avatar = ":material/person:" if role == "user" else ":material/smart_toy:"

        with st.chat_message(role, avatar=avatar):
            attachments = msg.get("attachments") or []
            if attachments:
                with st.container(horizontal=True):
                    for name in attachments:
                        st.badge(name, icon=":material/attach_file:", color="gray")

            reasoning = msg.get("reasoning")
            if role == "assistant" and reasoning:
                with st.expander("Thinking", icon=":material/psychology:"):
                    st.markdown(reasoning)

            st.markdown(msg.get("content", ""))

            if role == "assistant":
                caption = _format_meta_caption(msg.get("meta"))
                if caption:
                    st.caption(caption)

                with st.container(horizontal=True, vertical_alignment="center"):
                    st.feedback("thumbs", key=f"feedback_{chat_id}_{idx}")
                    if idx == last_idx:
                        if st.button(
                            "Regenerate",
                            icon=":material/refresh:",
                            key=f"regen_{chat_id}_{idx}",
                        ):
                            messages.pop()
                            st.session_state.pending_prompt = "__REGENERATE__"
                            st.rerun()


def handle_generation(
    active_chat: dict[str, Any],
    api_key: str,
    user_text: str | None = None,
    attachment_names: list[str] | None = None,
    attachment_context: str = "",
    regenerate: bool = False,
) -> None:
    """Append user turn (unless regenerating) and stream/invoke assistant reply."""
    if not api_key:
        st.warning(
            f"Missing `{PROVIDERS[st.session_state.provider].env_var}` in Streamlit Secrets (or add a key under Model & settings).",
            icon=":material/key:",
        )
        return

    messages = active_chat["messages"]

    if not regenerate and user_text is not None:
        display_text = user_text.strip() or (
            f"Please review the attached file(s): {', '.join(attachment_names or [])}"
        )
        if not messages:
            active_chat["title"] = _summarize_title(display_text)

        user_entry: dict[str, Any] = {
            "role": "user",
            "content": display_text,
        }
        if attachment_names:
            user_entry["attachments"] = attachment_names
        if attachment_context:
            user_entry["attachment_context"] = attachment_context

        messages.append(user_entry)
        with st.chat_message("user", avatar=":material/person:"):
            if attachment_names:
                with st.container(horizontal=True):
                    for name in attachment_names:
                        st.badge(name, icon=":material/attach_file:", color="gray")
            st.markdown(display_text)

    lc_messages = build_langchain_messages(
        messages,
        system_prompt=st.session_state.system_prompt,
        max_turns=int(st.session_state.max_turns),
    )

    meta = ResponseMeta(
        provider=st.session_state.provider,
        model=st.session_state.model_name,
    )

    with st.chat_message("assistant", avatar=":material/smart_toy:"):
        try:
            llm = create_chat_model(
                provider=st.session_state.provider,
                model_name=st.session_state.model_name,
                api_key=api_key,
                temperature=float(st.session_state.temperature),
                max_tokens=int(st.session_state.max_tokens),
                base_url=st.session_state.custom_base_url,
            )

            if st.session_state.stream_enabled:
                reply_text = st.write_stream(
                    stream_chat_response(llm, lc_messages, meta)
                )
                reply_str = str(reply_text)
            else:
                with st.status(":shimmer[Thinking...]", type="compact") as status:
                    reply_str = invoke_chat_response(llm, lc_messages, meta)
                    status.update(
                        label=f"Responded in {meta.latency_s}s",
                        state="complete",
                    )
                st.markdown(reply_str)

            messages.append(
                {
                    "role": "assistant",
                    "content": reply_str,
                    "reasoning": meta.reasoning,
                    "meta": {
                        "provider": meta.provider,
                        "model": meta.model,
                        "latency_s": meta.latency_s,
                        "input_tokens": meta.input_tokens,
                        "output_tokens": meta.output_tokens,
                    },
                }
            )
            st.rerun()

        except Exception as exc:
            st.error(
                f"Could not get a response from {st.session_state.provider}: {exc}",
                icon=":material/error:",
            )


def main() -> None:
    """Run the Streamlit application."""
    inject_chatgpt_theme()
    init_session_state()
    active_chat = st.session_state.conversations[st.session_state.active_chat_id]

    api_key, key_source = render_sidebar(active_chat)
    render_header(active_chat, key_source)

    if not active_chat["messages"]:
        render_empty_state()
    else:
        render_messages(active_chat)

    submission = st.chat_input(
        "Ask anything...",
        accept_file="multiple",
        file_type=SUPPORTED_FILE_TYPES,
        submit_mode="stop",
        key="chat_input",
    )

    pending = st.session_state.pending_prompt
    if pending:
        st.session_state.pending_prompt = None
        if pending == "__REGENERATE__":
            handle_generation(active_chat, api_key, regenerate=True)
        else:
            handle_generation(active_chat, api_key, user_text=pending)
    elif submission:
        text_val = getattr(submission, "text", "") or ""
        files = getattr(submission, "files", None) or []
        attachment_names: list[str] = []
        context_blocks: list[str] = []

        for uploaded in files:
            att = read_uploaded_attachment(uploaded)
            attachment_names.append(att.name)
            context_blocks.append(
                f"<attached_file name=\"{att.name}\">\n{att.content}\n</attached_file>"
            )

        handle_generation(
            active_chat,
            api_key,
            user_text=text_val,
            attachment_names=attachment_names,
            attachment_context="\n\n".join(context_blocks),
        )


main()
