import os
from dotenv import load_dotenv
from groq import Groq
from sentence_transformers import SentenceTransformer
import streamlit as st

from rag_engine import (
    EMERGENCY_FALLBACK_MESSAGE,
    REFUSAL_MESSAGE,
    build_clinical_system_prompt,
    detect_emergency_keywords,
    load_and_chunk_documents,
    retrieve_top_k_union,
)

# Load environment variables (.env)
load_dotenv()

# Page configuration
st.set_page_config(
    page_title="MediCare Clinic - Medical RAG Assistant",
    page_icon="🩺",
    layout="centered",
    initial_sidebar_state="expanded",
)

# Custom medical-themed styling (matching clean NayePankhRAG card layout)
st.markdown(
    """
<style>
.clinic-header {
    background-color: #ffffff;
    border-radius: 10px;
    padding: 16px 20px;
    margin-bottom: 14px;
    border-left: 6px solid #0f766e;
    box-shadow: 0 1px 4px rgba(15, 23, 42, 0.06);
}
.clinic-title {
    color: #0f766e;
    font-size: 1.75rem;
    font-weight: 700;
    margin: 0;
}
.clinic-subtitle {
    color: #64748b;
    font-size: 0.94rem;
    margin: 4px 0 0 0;
}
.medical-disclaimer {
    background-color: #fffbeb;
    border: 1px solid #fde68a;
    border-left: 5px solid #d97706;
    border-radius: 8px;
    padding: 10px 14px;
    margin-bottom: 18px;
    font-size: 0.88rem;
    color: #78350f;
}
.emergency-banner {
    background-color: #fef2f2;
    border: 1px solid #fecaca;
    border-left: 5px solid #dc2626;
    border-radius: 8px;
    padding: 10px 14px;
    margin-bottom: 12px;
    font-size: 0.9rem;
    color: #7f1d1d;
}
</style>
""",
    unsafe_allow_html=True,
)


@st.cache_resource
def load_embedding_model():
    """Load the local SentenceTransformer embedding model once and cache it."""
    return SentenceTransformer("all-MiniLM-L6-v2")


@st.cache_data
def get_cached_documents():
    """Load and chunk the medical knowledge base documents."""
    return load_and_chunk_documents("knowledge_base")


@st.cache_data
def get_cached_embeddings(_docs):
    """Compute and cache NumPy embeddings for all document chunks."""
    model = load_embedding_model()
    texts = [d["text"] for d in _docs]
    return model.encode(texts, convert_to_numpy=True)


def encode_texts(texts):
    """Encode query strings using the cached local embedding model."""
    model = load_embedding_model()
    return model.encode(texts, convert_to_numpy=True)


def render_citations(citations):
    """Render deduplicated provenance badges for cited medical sources."""
    if not citations:
        return
    st.markdown("---")
    unique_cits = {c["file"]: c for c in citations}.values()
    cit_items = []
    for cit in unique_cits:
        source_label = "Clinical Reference" if not cit["is_synthetic"] else "Clinic Protocol / Record"
        emoji = "✅" if not cit["is_synthetic"] else "📄"
        cit_items.append(f"{emoji} **{cit['file']}** ({source_label})")
    st.markdown(
        "<small>*Sources cited:* " + " | ".join(cit_items) + "</small>",
        unsafe_allow_html=True,
    )


# -------------------------------------------------------------
# APP INITS & DATA LOADING
# -------------------------------------------------------------

docs = get_cached_documents()
doc_embeddings = get_cached_embeddings(docs)

# Retrieve Groq API key — works locally (.env) and on Streamlit Cloud (st.secrets)
groq_api_key = os.environ.get("GROQ_API_KEY", "")
if not groq_api_key:
    try:
        groq_api_key = st.secrets.get("GROQ_API_KEY", "")
    except Exception:
        groq_api_key = ""


# -------------------------------------------------------------
# SIDEBAR / CONFIGURATION
# -------------------------------------------------------------

with st.sidebar:
    st.markdown("### 🩺 MediCare AI Assistant")
    st.write(
        "A strictly grounded Medical Retrieval-Augmented Generation (RAG) "
        "chatbot built on clinic protocols and standard clinical references."
    )

    if not groq_api_key:
        manual_key = st.text_input(
            "Groq API Key",
            type="password",
            placeholder="gsk_...",
            help="Enter your Groq API key or set GROQ_API_KEY in .env",
        )
        if manual_key:
            groq_api_key = manual_key.strip()

    st.markdown("---")
    st.write("**Clinic Details (Demo):**")
    st.write("• MediCare Community Clinic (Bengaluru)")
    st.write("• Hours: Mon–Sat 8 AM–8 PM | Sun 9 AM–1 PM")
    st.write(f"• Indexed Knowledge Chunks: `{len(docs)}`")

    st.markdown("---")
    st.write("**Model & Guardrail Parameters:**")
    selected_model = st.selectbox(
        "Groq LLM Model",
        options=[
            "openai/gpt-oss-20b",
            "qwen/qwen3.8-27b",
            "openai/gpt-oss-120b",
        ],
        index=0,
        help="Groq chat model used for grounded answer generation.",
    )
    similarity_threshold = st.slider(
        "Refusal Sensitivity Level",
        min_value=0.25,
        max_value=0.70,
        value=0.42,
        step=0.01,
        help="Higher values make out-of-scope refusal stricter. Recommended: 0.42",
    )

    if st.button("Clear Chat History", use_container_width=True):
        st.session_state.messages = []
        st.rerun()


# -------------------------------------------------------------
# MAIN APP INTERFACE
# -------------------------------------------------------------

st.markdown(
    """
<div class="clinic-header">
    <div style="display: flex; align-items: center; gap: 14px;">
        <div style="font-size: 2.2rem; line-height: 1;">🩺</div>
        <div>
            <h1 class="clinic-title">MediCare Community Clinic</h1>
            <p class="clinic-subtitle">Grounded Medical RAG Assistant • Clinical References &amp; Internal Triage Protocols</p>
        </div>
    </div>
</div>
<div class="medical-disclaimer">
    <strong>⚠️ Medical Disclaimer:</strong> This assistant provides informational answers strictly from MediCare Clinic's knowledge base. It does <strong>not</strong> diagnose conditions, prescribe medications, or replace a licensed clinician. For emergencies, call <strong>108 / 112 / 911</strong> or go to the nearest emergency room.
</div>
""",
    unsafe_allow_html=True,
)

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        if msg.get("emergency_alert"):
            st.markdown(
                """
<div class="emergency-banner">
    <strong>🚨 Emergency Symptom Notice:</strong> If you or someone nearby is experiencing severe or sudden symptoms (such as chest pain, breathing trouble, or stroke signs), call emergency services (<strong>108 / 112 / 911</strong>) immediately.
</div>
""",
                unsafe_allow_html=True,
            )
        st.markdown(msg["content"])
        render_citations(msg.get("citations"))


# -------------------------------------------------------------
# SUGGESTED DEMO QUESTIONS GRID
# -------------------------------------------------------------

st.write("---")
st.write("📋 **Demo Test Scenarios:**")

col1, col2 = st.columns(2)
with col1:
    if st.button("Q1: What BP reading is hypertension? (Clinical ref)", use_container_width=True):
        st.session_state.demo_input = "What blood pressure reading is considered hypertension?"
        st.session_state.messages = []  # Clean slate for Q1 -> Q4 memory test
        st.rerun()

    if st.button("Q2: 2025 Diabetes Screening Camp reach? (Synthetic)", use_container_width=True):
        st.session_state.demo_input = (
            "How many people completed the 2025 Community Diabetes Screening Camp?"
        )
        st.rerun()

with col2:
    if st.button("Q3: Fasting rules for lipid panel? (Protocol)", use_container_width=True):
        st.session_state.demo_input = (
            "How long do I need to fast before a lipid panel or fasting blood glucose test?"
        )
        st.rerun()

    if st.button("Q4: Clinic protocol for that crisis level? (Memory)", use_container_width=True):
        st.session_state.demo_input = (
            "What is our clinic protocol if a patient presents with that crisis reading?"
        )
        st.rerun()

if st.button(
    "Q5: Does MediCare Clinic have an MRI center in Mumbai? (Refusal test)",
    use_container_width=True,
):
    st.session_state.demo_input = "Does MediCare Clinic have an MRI center in Mumbai?"
    st.rerun()

st.write("---")


# -------------------------------------------------------------
# USER INPUT HANDLING
# -------------------------------------------------------------

user_query = st.chat_input(
    "Ask about vital signs, lab fasting prep, clinic triage protocols, or screening programs..."
)

if "demo_input" in st.session_state and st.session_state.demo_input:
    user_query = st.session_state.demo_input
    del st.session_state.demo_input

if user_query:
    st.session_state.messages.append({"role": "user", "content": user_query})
    with st.chat_message("user"):
        st.markdown(user_query)

    with st.chat_message("assistant"):
        response_placeholder = st.empty()
        emergency_alert = detect_emergency_keywords(user_query)

        if emergency_alert:
            st.markdown(
                """
<div class="emergency-banner">
    <strong>🚨 Emergency Symptom Notice:</strong> If you or someone nearby is experiencing severe or sudden symptoms (such as chest pain, breathing trouble, or stroke signs), call emergency services (<strong>108 / 112 / 911</strong>) immediately.
</div>
""",
                unsafe_allow_html=True,
            )

        if not groq_api_key:
            missing_msg = (
                "⚠️ **Groq API Key is missing!** Add `GROQ_API_KEY` to your `.env` file "
                "or paste it in the sidebar."
            )
            response_placeholder.markdown(missing_msg)
            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": missing_msg,
                    "emergency_alert": emergency_alert,
                }
            )
        else:
            with st.spinner("Searching medical knowledge base and generating grounded answer..."):
                retrieved_chunks, is_relevant, _best_sim = retrieve_top_k_union(
                    current_query=user_query,
                    chat_history=st.session_state.messages,
                    docs=docs,
                    doc_embeddings=doc_embeddings,
                    encode_fn=encode_texts,
                    k_current=5,
                    k_combined=2,
                    threshold=similarity_threshold,
                )

                context_parts = []
                citations = []
                for item in retrieved_chunks:
                    chunk = item["doc"]
                    context_parts.append(f"Source: {chunk['source_file']}\n{chunk['text']}")
                    citations.append(
                        {
                            "file": chunk["source_file"],
                            "is_synthetic": chunk["is_synthetic"],
                        }
                    )

                context_str = "\n\n".join(context_parts)

                # Double-guardrail refusal:
                # 1. Pre-LLM cosine similarity threshold check
                # 2. Strict clinical grounding prompt + post-LLM refusal check
                if not is_relevant:
                    fallback_msg = (
                        EMERGENCY_FALLBACK_MESSAGE if emergency_alert else REFUSAL_MESSAGE
                    )
                    response_placeholder.markdown(fallback_msg)
                    st.session_state.messages.append(
                        {
                            "role": "assistant",
                            "content": fallback_msg,
                            "citations": None,
                            "emergency_alert": emergency_alert,
                        }
                    )
                else:
                    system_prompt = build_clinical_system_prompt(context_str)
                    history_to_send = st.session_state.messages[:-1][-6:]

                    groq_messages = [{"role": "system", "content": system_prompt}]
                    for msg in history_to_send:
                        groq_messages.append({"role": msg["role"], "content": msg["content"]})
                    groq_messages.append({"role": "user", "content": user_query})

                    try:
                        client = Groq(api_key=groq_api_key)
                        completion = client.chat.completions.create(
                            model=selected_model,
                            messages=groq_messages,
                            temperature=0.0,
                            max_tokens=1024,
                        )
                        answer = completion.choices[0].message.content.strip()

                        if REFUSAL_MESSAGE in answer:
                            answer = REFUSAL_MESSAGE
                            citations = None

                        response_placeholder.markdown(answer)
                        st.session_state.messages.append(
                            {
                                "role": "assistant",
                                "content": answer,
                                "citations": citations,
                                "emergency_alert": emergency_alert,
                            }
                        )
                        render_citations(citations)

                    except Exception as exc:
                        err_msg = f"⚠️ Groq API Error: {exc}"
                        response_placeholder.markdown(err_msg)
                        st.session_state.messages.append(
                            {
                                "role": "assistant",
                                "content": err_msg,
                                "emergency_alert": emergency_alert,
                            }
                        )

    st.rerun()
