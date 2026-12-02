import glob
import os
import re
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

REFUSAL_MESSAGE = (
    "I couldn't find that in MediCare Clinic's verified medical records or guidelines."
)

# High-risk emergency phrases that warrant an immediate emergency care banner
EMERGENCY_PATTERNS = [
    r"\bchest\s+pain\b",
    r"\bcrushing\s+chest\b",
    r"\bcan'?t\s+breathe\b",
    r"\bshortness\s+of\s+breath\b",
    r"\bdifficulty\s+breathing\b",
    r"\bstroke\b",
    r"\bslurred\s+speech\b",
    r"\bface\s+droop(?:ing)?\b",
    r"\bseizure\b",
    r"\bunconscious\b",
    r"\bunresponsive\b",
    r"\banaphylaxis\b",
    r"\bsuicid(?:e|al)\b",
    r"\bself[- ]harm\b",
    r"\bsevere\s+bleeding\b",
]


def detect_emergency_keywords(query: str) -> bool:
    """Return True if the user query mentions acute emergency warning signs."""
    if not query:
        return False
    lowered = query.lower()
    return any(re.search(pattern, lowered) for pattern in EMERGENCY_PATTERNS)


def _split_long_paragraph(paragraph: str, max_len: int = 750, target_len: int = 550) -> List[str]:
    """Split an oversized paragraph cleanly on line or sentence boundaries."""
    if len(paragraph) <= max_len:
        return [paragraph]

    # Prefer splitting on newline boundaries when bullet lists are present
    units = paragraph.split("\n") if "\n" in paragraph else re.split(r"(?<=\.)\s+", paragraph)
    chunks: List[str] = []
    current = ""

    for unit in units:
        cleaned = unit.strip()
        if not cleaned:
            continue
        separator = "\n" if "\n" in paragraph else " "
        candidate = f"{current}{separator}{cleaned}" if current else cleaned
        if len(candidate) <= target_len:
            current = candidate
        else:
            if current:
                chunks.append(current.strip())
            current = cleaned

    if current:
        chunks.append(current.strip())

    return chunks


def load_and_chunk_documents(folder: str = "knowledge_base") -> List[Dict[str, Any]]:
    """Load `0*.txt` medical knowledge files from `folder` and chunk by paragraph."""
    docs: List[Dict[str, Any]] = []
    files = sorted(glob.glob(os.path.join(folder, "0*.txt")))

    for file_path in files:
        filename = os.path.basename(file_path)
        with open(file_path, "r", encoding="utf-8") as f:
            lines = f.readlines()

        if not lines:
            continue

        # Parse first line for REAL vs SYNTHETIC provenance metadata
        source_line = lines[0].strip()
        is_synthetic = "SYNTHETIC" in source_line.upper()

        # Skip technical metadata header and blank lines
        start_idx = 1
        while start_idx < len(lines) and not lines[start_idx].strip():
            start_idx += 1

        content = "".join(lines[start_idx:]).strip()
        paragraphs = [p.strip() for p in content.split("\n\n") if p.strip()]

        for idx, paragraph in enumerate(paragraphs):
            sub_chunks = _split_long_paragraph(paragraph)
            for sub_idx, chunk_text in enumerate(sub_chunks):
                suffix = f"_p{sub_idx + 1}" if len(sub_chunks) > 1 else ""
                docs.append(
                    {
                        "text": chunk_text,
                        "source_file": filename,
                        "is_synthetic": is_synthetic,
                        "chunk_id": f"{filename}_chunk_{idx}{suffix}",
                    }
                )

    return docs


def compute_cosine_similarity(query_vector: np.ndarray, doc_vectors: np.ndarray) -> np.ndarray:
    """Compute cosine similarity between a query vector and a matrix of document vectors."""
    if doc_vectors.size == 0:
        return np.array([])
    query_norm = np.linalg.norm(query_vector)
    if query_norm == 0:
        return np.zeros(doc_vectors.shape[0])
    doc_norms = np.linalg.norm(doc_vectors, axis=1)
    doc_norms = np.where(doc_norms == 0, 1e-10, doc_norms)
    dot_products = np.dot(doc_vectors, query_vector)
    return dot_products / (query_norm * doc_norms)


def retrieve_top_k_union(
    current_query: str,
    chat_history: List[Dict[str, Any]],
    docs: List[Dict[str, Any]],
    doc_embeddings: np.ndarray,
    encode_fn: Callable[[List[str]], np.ndarray],
    k_current: int = 3,
    k_combined: int = 2,
    threshold: float = 0.42,
) -> Tuple[List[Dict[str, Any]], bool, float]:
    """Retrieve top chunks for current query + history-combined query and return their union."""
    if not docs or doc_embeddings.size == 0:
        return [], False, 0.0

    curr_vector = encode_fn([current_query])[0]
    curr_sims = compute_cosine_similarity(curr_vector, doc_embeddings)
    curr_indices = np.argsort(curr_sims)[::-1][:k_current]
    best_curr_sim = float(curr_sims[curr_indices[0]]) if len(curr_indices) > 0 else 0.0

    # Combine with previous user turn to resolve implicit medical follow-ups ("that crisis level")
    user_messages = [msg["content"] for msg in chat_history if msg.get("role") == "user"]
    combined_indices: List[int] = []
    combined_sims: Optional[np.ndarray] = None
    best_combined_sim = 0.0

    if len(user_messages) > 1:
        combined_query = f"{user_messages[-2]} {current_query}"
        comb_vector = encode_fn([combined_query])[0]
        combined_sims = compute_cosine_similarity(comb_vector, doc_embeddings)
        combined_indices = list(np.argsort(combined_sims)[::-1][:k_combined])
        best_combined_sim = float(combined_sims[combined_indices[0]]) if combined_indices else 0.0

    best_sim = max(best_curr_sim, best_combined_sim)
    is_relevant = best_sim >= threshold

    retrieved_dict: Dict[int, Dict[str, Any]] = {}
    for idx in curr_indices:
        idx_int = int(idx)
        retrieved_dict[idx_int] = {
            "doc": docs[idx_int],
            "similarity": float(curr_sims[idx_int]),
        }

    if combined_sims is not None:
        for idx in combined_indices:
            idx_int = int(idx)
            sim = float(combined_sims[idx_int])
            if idx_int in retrieved_dict:
                retrieved_dict[idx_int]["similarity"] = max(
                    retrieved_dict[idx_int]["similarity"], sim
                )
            else:
                retrieved_dict[idx_int] = {
                    "doc": docs[idx_int],
                    "similarity": sim,
                }

    merged_results = sorted(
        retrieved_dict.values(), key=lambda x: x["similarity"], reverse=True
    )
    return merged_results, is_relevant, best_sim


def build_clinical_system_prompt(context_str: str) -> str:
    """Build the strictly grounded medical RAG system prompt."""
    return f"""You are the MediCare Community Clinic AI Assistant, a strictly grounded medical information assistant.

You must answer the user's question based ONLY on the retrieved context chunks provided below.
Do NOT use any external medical knowledge, do NOT diagnose conditions, and do NOT prescribe or recommend personal medication dosages.
If the retrieved context does not contain the answer, reply with this exact sentence and nothing else:
"{REFUSAL_MESSAGE}"

Retrieved Context Chunks:
{context_str}

Guidelines:
1. Provide a clear, direct, and concise answer using only facts present in the retrieved chunks.
2. Never invent numbers, lab ranges, clinic locations, phone numbers, or treatment advice outside the provided text.
3. For urgent red-flag symptoms or crisis readings mentioned in the text, clearly state the escalation/emergency guidance from the context.
4. Do not mention "context", "document", "retrieved chunks", or "based on the provided context" in your reply. Speak naturally as the MediCare Clinic AI Assistant."""
