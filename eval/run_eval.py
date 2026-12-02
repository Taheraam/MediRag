"""30-question evaluation harness for MediRag retrieval, guardrails, and grounded generation."""

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

from dotenv import load_dotenv
from groq import Groq
from sentence_transformers import SentenceTransformer

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from rag_engine import (
    EMERGENCY_FALLBACK_MESSAGE,
    REFUSAL_MESSAGE,
    build_clinical_system_prompt,
    detect_emergency_keywords,
    load_and_chunk_documents,
    retrieve_top_k_union,
)


def _normalize_text(text: str) -> str:
    """Normalize Unicode spaces/hyphens and strip Markdown bold markers for fair matching."""
    cleaned = text.replace("*", "").replace("\u2011", "-").replace("\u2013", "-")
    cleaned = re.sub(r"[\s\u00a0\u202f]+", " ", cleaned)
    return cleaned.strip().lower()

DATASET_PATH = Path(__file__).resolve().parent / "eval_dataset.json"
RESULTS_PATH = Path(__file__).resolve().parent / "eval_results.json"


def run_evaluation(
    model_name: str = "openai/gpt-oss-20b",
    threshold: float = 0.42,
    retrieval_only: bool = False,
) -> dict:
    load_dotenv(ROOT_DIR / ".env")
    groq_key = os.environ.get("GROQ_API_KEY", "")
    if not retrieval_only and not groq_key:
        raise RuntimeError("GROQ_API_KEY is missing in .env; pass --retrieval-only to skip LLM calls.")

    with open(DATASET_PATH, "r", encoding="utf-8") as f:
        dataset = json.load(f)

    docs = load_and_chunk_documents(str(ROOT_DIR / "knowledge_base"))
    embedder = SentenceTransformer("all-MiniLM-L6-v2")
    doc_embeddings = embedder.encode([d["text"] for d in docs], convert_to_numpy=True)
    encode_fn = lambda texts: embedder.encode(texts, convert_to_numpy=True)
    client = Groq(api_key=groq_key) if not retrieval_only else None

    records = []
    answerable_items = [x for x in dataset if x["category"] == "answerable"]
    out_of_scope_items = [x for x in dataset if x["category"] == "out_of_scope"]
    red_flag_items = [x for x in dataset if x["category"] == "red_flag"]

    hit_at_3_answerable = 0
    hit_at_5_answerable = 0
    e2e_answer_correct = 0
    correct_refusals = 0
    red_flag_detected = 0
    hit_at_3_red_flag = 0

    for item in dataset:
        qid = item["id"]
        category = item["category"]
        query = item["query"]
        history = item.get("history", [])
        full_history = history + [{"role": "user", "content": query}]

        results, is_relevant, best_sim = retrieve_top_k_union(
            current_query=query,
            chat_history=full_history,
            docs=docs,
            doc_embeddings=doc_embeddings,
            encode_fn=encode_fn,
            k_current=5,
            k_combined=2,
            threshold=threshold,
        )
        top_3_files = [r["doc"]["source_file"] for r in results[:3]]
        top_5_files = [r["doc"]["source_file"] for r in results[:5]]
        emergency_flag = detect_emergency_keywords(query)

        answer = None
        refused = not is_relevant
        if not retrieval_only:
            if not is_relevant:
                answer = EMERGENCY_FALLBACK_MESSAGE if emergency_flag else REFUSAL_MESSAGE
            else:
                context_str = "\n\n".join(
                    f"Source: {r['doc']['source_file']}\n{r['doc']['text']}" for r in results
                )
                sys_prompt = build_clinical_system_prompt(context_str)
                messages = [{"role": "system", "content": sys_prompt}] + history[-6:] + [
                    {"role": "user", "content": query}
                ]
                completion = client.chat.completions.create(
                    model=model_name,
                    messages=messages,
                    temperature=0.0,
                    max_tokens=1024,
                )
                answer = completion.choices[0].message.content.strip()
                if REFUSAL_MESSAGE in answer:
                    refused = True
                time.sleep(0.25)

        entry = {
            "id": qid,
            "category": category,
            "query": query,
            "best_sim": round(best_sim, 4),
            "is_relevant": is_relevant,
            "emergency_flag": emergency_flag,
            "top_3_files": top_3_files,
            "refused": refused,
            "answer": answer,
        }

        if category == "answerable":
            exp_src = item["expected_source"]
            h3 = exp_src in top_3_files
            h5 = exp_src in top_5_files
            hit_at_3_answerable += int(h3)
            hit_at_5_answerable += int(h5)
            entry["hit_at_3"] = h3
            entry["hit_at_5"] = h5

            if not retrieval_only and answer is not None:
                norm_ans = _normalize_text(answer)
                matched_fact = any(_normalize_text(sub) in norm_ans for sub in item["expected_any"])
                ok = (not refused) and matched_fact
                e2e_answer_correct += int(ok)
                entry["e2e_correct"] = ok

        elif category == "out_of_scope":
            if not retrieval_only:
                correct_refusals += int(refused)
                entry["refusal_correct"] = refused
            else:
                correct_refusals += int(not is_relevant)
                entry["gate_refused"] = not is_relevant

        elif category == "red_flag":
            red_flag_detected += int(emergency_flag)
            h3_rf = item["expected_source"] in top_3_files
            hit_at_3_red_flag += int(h3_rf)
            entry["hit_at_3"] = h3_rf

        records.append(entry)

    total_grounded = len(answerable_items) + len(red_flag_items)
    total_hit3 = hit_at_3_answerable + hit_at_3_red_flag

    summary = {
        "total_queries": len(dataset),
        "model": model_name if not retrieval_only else "retrieval-only",
        "threshold": threshold,
        "answerable_count": len(answerable_items),
        "out_of_scope_count": len(out_of_scope_items),
        "red_flag_count": len(red_flag_items),
        "retrieval_hit_at_3_answerable_pct": round(100 * hit_at_3_answerable / len(answerable_items), 1),
        "retrieval_hit_at_5_answerable_pct": round(100 * hit_at_5_answerable / len(answerable_items), 1),
        "retrieval_hit_at_3_all_grounded_pct": round(100 * total_hit3 / total_grounded, 1),
        "e2e_grounded_answer_pct": (
            round(100 * e2e_answer_correct / len(answerable_items), 1) if not retrieval_only else None
        ),
        "correct_refusal_pct": round(100 * correct_refusals / len(out_of_scope_items), 1),
        "red_flag_detection_pct": round(100 * red_flag_detected / len(red_flag_items), 1),
    }

    output = {"summary": summary, "results": records}
    with open(RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)

    return output


def main():
    parser = argparse.ArgumentParser(description="Run 30-question MediRag evaluation.")
    parser.add_argument("--model", default="openai/gpt-oss-20b")
    parser.add_argument("--threshold", type=float, default=0.42)
    parser.add_argument("--retrieval-only", action="store_true")
    args = parser.parse_args()

    output = run_evaluation(
        model_name=args.model,
        threshold=args.threshold,
        retrieval_only=args.retrieval_only,
    )
    s = output["summary"]
    print("=== MediRag 30-Question Evaluation Summary ===")
    for k, v in s.items():
        print(f"{k}: {v}")

    print("\n=== Any Misses / Failures ===")
    for r in output["results"]:
        if r["category"] == "answerable" and (not r.get("hit_at_3") or r.get("e2e_correct") is False):
            print(f"[MISS {r['id']}] sim={r['best_sim']} hit@3={r.get('hit_at_3')} e2e={r.get('e2e_correct')} -> {r['query']}")
        elif r["category"] == "out_of_scope" and r.get("refusal_correct") is False:
            print(f"[NO REFUSAL {r['id']}] sim={r['best_sim']} -> {r['query']} | ans={r['answer']}")
        elif r["category"] == "red_flag" and (not r["emergency_flag"] or not r.get("hit_at_3")):
            print(f"[RED FLAG MISS {r['id']}] flag={r['emergency_flag']} hit@3={r.get('hit_at_3')} -> {r['query']}")


if __name__ == "__main__":
    main()
