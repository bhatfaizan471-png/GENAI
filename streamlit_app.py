"""GENAI Assistant — Interactive, responsive multi-provider chat interface."""

from __future__ import annotations

import uuid
from datetime import datetime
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
    page_title="GENAI Assistant",
    page_icon=":material/auto_awesome:",
    layout="centered",
    initial_sidebar_state="auto",
)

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


def _summarize_title(text: str) -> str:
    clean = " ".join(text.strip().split())
    if not clean:
        return "File chat"
    return clean if len(clean) <= 36 else f"{clean[:33]}..."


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


@st.dialog("Connect an API key")
def open_api_key_dialog() -> None:
    """Quick modal for adding a session-only API key (handy on mobile)."""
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
            if entered_key.strip():
                st.session_state.user_api_keys[selected_provider] = entered_key.strip()
                st.session_state.provider = selected_provider
                st.session_state.model_name = spec.default_model
                st.toast(f"{selected_provider} key saved for this session.")
            else:
                st.session_state.user_api_keys.pop(selected_provider, None)
            st.rerun()


def render_sidebar(active_chat: dict[str, Any]) -> tuple[str, str]:
    """Render navigation, chat history, and model configuration in the sidebar."""
    with st.sidebar:
        st.subheader("Conversations", icon=":material/forum:")

        with st.container(horizontal=True):
            if st.button(
                "New chat",
                icon=":material/add_comment:",
                type="primary",
                width="stretch",
                key="new_chat_btn",
            ):
                _create_and_select_chat()
                st.rerun()

            if st.button(
                "Clear",
                icon=":material/delete_sweep:",
                disabled=not active_chat["messages"],
                help="Clear messages in the current chat",
                key="clear_chat_sidebar_btn",
            ):
                active_chat["messages"] = []
                active_chat["title"] = "New chat"
                st.rerun()

        chat_ids = list(reversed(list(st.session_state.conversations.keys())))
        if len(chat_ids) > 1:
            selected_id = st.selectbox(
                "Active conversation",
                options=chat_ids,
                index=chat_ids.index(st.session_state.active_chat_id),
                format_func=lambda cid: (
                    f"{st.session_state.conversations[cid]['title']} "
                    f"({len(st.session_state.conversations[cid]['messages'])})"
                ),
                label_visibility="collapsed",
                key="chat_selector",
            )
            if selected_id != st.session_state.active_chat_id:
                st.session_state.active_chat_id = selected_id
                st.rerun()

        st.space("small")
        st.subheader("Model setup", icon=":material/tune:")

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
        api_key, key_source = resolve_api_key(
            spec.env_var,
            st.session_state.user_api_keys.get(st.session_state.provider, ""),
        )

        if key_source in ("server", "secrets"):
            st.badge("Server key active", icon=":material/check_circle:", color="green")
        elif key_source == "session":
            st.badge("Session key active", icon=":material/key:", color="blue")
        else:
            st.badge("API key required", icon=":material/warning:", color="orange")

        model_options = list(spec.models)
        if st.session_state.model_name not in model_options:
            model_options.insert(0, st.session_state.model_name)

        chosen_model = st.selectbox(
            "Model",
            options=model_options,
            index=model_options.index(st.session_state.model_name),
            accept_new_options=True,
            help="Pick a curated model or type any supported model ID.",
            key="model_select",
        )
        if chosen_model:
            st.session_state.model_name = chosen_model

        with st.expander(
            "API key",
            icon=":material/key:",
            expanded=(key_source == "missing"),
        ):
            session_key = st.text_input(
                f"{spec.env_var} (session override)",
                value=st.session_state.user_api_keys.get(st.session_state.provider, ""),
                type="password",
                placeholder="Paste key to override or enable...",
                key=f"sidebar_key_{st.session_state.provider}",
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

            if spec.docs_url:
                st.caption(f"Need a key? Create one at [{spec.name}]({spec.docs_url}).")

        with st.expander("Assistant & parameters", icon=":material/sliders:"):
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
                height=96,
                placeholder="Define how the assistant should behave...",
                key="system_prompt_input",
            )
            st.session_state.temperature = st.slider(
                "Temperature",
                min_value=0.0,
                max_value=1.5,
                value=0.7,
                step=0.1,
                help="Lower is more deterministic; higher is more creative.",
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
                help="Number of recent user/assistant turns sent to the model.",
                key="turns_slider",
            )
            st.session_state.stream_enabled = st.toggle(
                "Stream responses",
                value=True,
                key="stream_toggle",
            )

        st.space("small")
        st.caption(
            "Session keys stay in memory only and are never saved or logged."
        )

    # Re-resolve in case user edited the key inside the expander above
    return resolve_api_key(
        spec.env_var,
        st.session_state.user_api_keys.get(st.session_state.provider, ""),
    )


def render_header(
    active_chat: dict[str, Any],
    key_source: str,
) -> None:
    """Render top title, live status pills, and export controls."""
    st.title("GENAI assistant", icon=":material/auto_awesome:")

    with st.container(horizontal=True, vertical_alignment="center"):
        st.badge(
            f"{st.session_state.provider} · {st.session_state.model_name}",
            icon=":material/memory:",
            color="blue",
        )
        st.badge(
            st.session_state.persona,
            icon=":material/psychology:",
            color="violet",
        )
        msg_count = len(active_chat["messages"])
        if msg_count:
            st.badge(f"{msg_count} msgs", icon=":material/chat:", color="gray")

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
        with st.container(border=True):
            with st.container(horizontal=True, vertical_alignment="center"):
                st.markdown(
                    f"**Connect {st.session_state.provider}** — No `{PROVIDERS[st.session_state.provider].env_var}` "
                    "was found on the server. Add a temporary key or switch to a configured provider."
                )
                if st.button(
                    "Add API key",
                    type="primary",
                    icon=":material/key:",
                    key="inline_add_key_btn",
                ):
                    open_api_key_dialog()


def render_empty_state() -> None:
    """Show onboarding overview and clickable starter prompts when chat is empty."""
    with st.container(border=True):
        st.markdown(
            "Ask questions, brainstorm ideas, debug code, or attach text files. "
            "Switch models anytime in the sidebar."
        )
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
    """Render full conversation history with reasoning, metadata, and feedback."""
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
                    st.feedback(
                        "thumbs",
                        key=f"feedback_{chat_id}_{idx}",
                    )
                    if idx == last_idx:
                        if st.button(
                            "Regenerate",
                            icon=":material/refresh:",
                            key=f"regen_{chat_id}_{idx}",
                        ):
                            # Remove last assistant reply and re-run last user prompt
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
            f"Please add a {st.session_state.provider} API key before sending a message.",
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
    init_session_state()
    active_chat = st.session_state.conversations[st.session_state.active_chat_id]

    api_key, key_source = render_sidebar(active_chat)
    render_header(active_chat, key_source)

    if not active_chat["messages"]:
        render_empty_state()
    else:
        render_messages(active_chat)

    submission = st.chat_input(
        "Ask anything or attach text/code files...",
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
