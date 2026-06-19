from pathlib import Path

import streamlit as st
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
CHECKPOINT_DIR = Path(__file__).resolve().parent / "checkpoint-68"

SYSTEM_PROMPT = (
    "You are Vipra Sharma's portfolio assistant. Answer questions about Vipra's "
    "skills, experience, projects, education, and professional background. "
    "Be friendly, clear, and concise."
)

SUGGESTED_QUESTIONS = [
    "Who is Vipra Sharma?",
    "What are your strongest technical skills?",
    "Tell me about your projects.",
    "What is your professional background?",
    "What role are you targeting?",
]


@st.cache_resource(show_spinner="Loading portfolio assistant...")
def load_model():
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        torch_dtype=torch.float32,
        low_cpu_mem_usage=True,
    )

    model = PeftModel.from_pretrained(base_model, str(CHECKPOINT_DIR))
    model.eval()
    return model, tokenizer


def generate_response(model, tokenizer, messages: list[dict]) -> str:
    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )

    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=200,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
            repetition_penalty=1.1,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )

    generated_tokens = output[0][inputs["input_ids"].shape[1] :]
    return tokenizer.decode(generated_tokens, skip_special_tokens=True).strip()


def init_session_state():
    if "messages" not in st.session_state:
        st.session_state.messages = [
            {
                "role": "assistant",
                "content": (
                    "Hi! I'm Vipra Sharma's AI portfolio assistant. "
                    "Ask me about my skills, experience, projects, or background."
                ),
            }
        ]


def apply_custom_styles():
    st.markdown(
        """
        <style>
        .block-container {
            max-width: 900px;
            padding-top: 1.5rem;
            padding-bottom: 4rem;
        }

        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, #0f172a 0%, #1e293b 100%);
        }

        [data-testid="stSidebar"] * {
            color: #e2e8f0 !important;
        }

        .portfolio-hero {
            background: linear-gradient(135deg, #0f172a 0%, #1d4ed8 55%, #7c3aed 100%);
            border-radius: 18px;
            padding: 1.5rem 1.75rem;
            margin-bottom: 1.25rem;
            color: white;
            box-shadow: 0 18px 40px rgba(15, 23, 42, 0.18);
        }

        .portfolio-hero h1 {
            margin: 0;
            font-size: 1.9rem;
            line-height: 1.2;
        }

        .portfolio-hero p {
            margin: 0.65rem 0 0;
            opacity: 0.92;
            font-size: 1rem;
        }

        .chat-bubble-user {
            background: #2563eb;
            color: white;
            padding: 0.85rem 1rem;
            border-radius: 16px 16px 4px 16px;
            margin-left: 2rem;
        }

        .chat-bubble-assistant {
            background: #f8fafc;
            color: #0f172a;
            border: 1px solid #e2e8f0;
            padding: 0.85rem 1rem;
            border-radius: 16px 16px 16px 4px;
            margin-right: 2rem;
        }

        div[data-testid="stChatMessage"] {
            background: transparent;
            border: none;
            padding-left: 0;
            padding-right: 0;
        }

        .stChatFloatingInputContainer {
            bottom: 1rem;
        }

        .sidebar-card {
            background: rgba(255, 255, 255, 0.06);
            border: 1px solid rgba(255, 255, 255, 0.12);
            border-radius: 14px;
            padding: 0.9rem 1rem;
            margin-bottom: 0.85rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar():
    with st.sidebar:
        st.markdown("### Portfolio Chat")
        st.markdown(
            '<div class="sidebar-card">AI Engineer focused on Generative AI, LLMs, RAG, and AWS.</div>',
            unsafe_allow_html=True,
        )

        st.markdown("**Try asking**")
        for question in SUGGESTED_QUESTIONS:
            if st.button(question, key=f"suggest_{question}", use_container_width=True):
                st.session_state.pending_prompt = question

        st.markdown("---")
        st.markdown("**Links**")
        st.link_button("GitHub", "https://github.com/VipraSharma270", use_container_width=True)

        if st.button("Clear chat", use_container_width=True):
            st.session_state.messages = [
                {
                    "role": "assistant",
                    "content": (
                        "Chat cleared. Ask me anything about Vipra's portfolio."
                    ),
                }
            ]
            st.session_state.pending_prompt = None
            st.rerun()


def render_chat_history():
    for message in st.session_state.messages:
        avatar = "🧑‍💻" if message["role"] == "user" else "🤖"
        with st.chat_message(message["role"], avatar=avatar):
            bubble_class = (
                "chat-bubble-user"
                if message["role"] == "user"
                else "chat-bubble-assistant"
            )
            st.markdown(
                f'<div class="{bubble_class}">{message["content"]}</div>',
                unsafe_allow_html=True,
            )


def main():
    st.set_page_config(
        page_title="Vipra Sharma | Portfolio Chat",
        page_icon="💬",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    apply_custom_styles()
    init_session_state()
    render_sidebar()

    st.markdown(
        """
        <div class="portfolio-hero">
            <h1>Vipra Sharma</h1>
            <p>AI Engineer portfolio chatbot — ask about my experience, skills, and projects.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    model, tokenizer = load_model()
    render_chat_history()

    prompt = st.session_state.pop("pending_prompt", None)
    if prompt is None:
        prompt = st.chat_input("Ask about my skills, projects, or experience...")

    if prompt:
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user", avatar="🧑‍💻"):
            st.markdown(
                f'<div class="chat-bubble-user">{prompt}</div>',
                unsafe_allow_html=True,
            )

        conversation = [{"role": "system", "content": SYSTEM_PROMPT}]
        for message in st.session_state.messages:
            if message["role"] in {"user", "assistant"}:
                conversation.append(message)

        with st.chat_message("assistant", avatar="🤖"):
            with st.spinner("Thinking..."):
                try:
                    response = generate_response(model, tokenizer, conversation)
                except Exception as exc:
                    response = (
                        "Sorry, I ran into an error while generating a response. "
                        f"Please try again. ({exc})"
                    )

            st.session_state.messages.append(
                {"role": "assistant", "content": response}
            )
            st.markdown(
                f'<div class="chat-bubble-assistant">{response}</div>',
                unsafe_allow_html=True,
            )


if __name__ == "__main__":
    main()
