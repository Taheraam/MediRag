import os
import unittest

import numpy as np

from rag_engine import (
    REFUSAL_MESSAGE,
    build_clinical_system_prompt,
    compute_cosine_similarity,
    detect_emergency_keywords,
    load_and_chunk_documents,
    retrieve_top_k_union,
)

KB_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "knowledge_base")


class TestMedicalRagEngine(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.docs = load_and_chunk_documents(KB_DIR)

    def test_loads_all_five_documents_with_provenance(self):
        files = {d["source_file"] for d in self.docs}
        self.assertEqual(len(files), 5)
        real_docs = [d for d in self.docs if not d["is_synthetic"]]
        synth_docs = [d for d in self.docs if d["is_synthetic"]]
        self.assertTrue(any(d["source_file"] == "01_clinical_reference_vitals_and_first_aid.txt" for d in real_docs))
        self.assertTrue(len(synth_docs) > 0)

    def test_emergency_keyword_detection(self):
        self.assertTrue(detect_emergency_keywords("I have sudden chest pain and shortness of breath"))
        self.assertTrue(detect_emergency_keywords("What are stroke symptoms?"))
        self.assertFalse(detect_emergency_keywords("How long should I fast for a lipid panel?"))

    def test_cosine_similarity_handles_zero_vectors(self):
        doc_vecs = np.array([[1.0, 0.0], [0.0, 0.0]], dtype=float)
        sims = compute_cosine_similarity(np.array([1.0, 0.0]), doc_vecs)
        self.assertAlmostEqual(float(sims[0]), 1.0)
        self.assertAlmostEqual(float(sims[1]), 0.0)

        zero_sims = compute_cosine_similarity(np.array([0.0, 0.0]), doc_vecs)
        self.assertTrue(np.all(zero_sims == 0.0))

    def test_union_retrieval_and_threshold_refusal(self):
        # Deterministic keyword bag encoder for unit testing retrieval mechanics
        vocab = ["hypertension", "crisis", "protocol", "triage", "fasting", "lipid", "mumbai"]

        def fake_encode(texts):
            vecs = []
            for text in texts:
                lowered = text.lower()
                vecs.append([1.0 if term in lowered else 0.0 for term in vocab])
            return np.array(vecs, dtype=float)

        doc_vecs = fake_encode([d["text"] for d in self.docs])

        # Follow-up question relies on previous turn mentioning hypertension crisis
        history = [
            {"role": "user", "content": "What blood pressure is a hypertensive crisis?"},
            {"role": "assistant", "content": "Above 180/120 mmHg."},
            {"role": "user", "content": "What is the clinic triage protocol for that?"},
        ]
        results, is_relevant, best_sim = retrieve_top_k_union(
            current_query="What is the clinic triage protocol for that?",
            chat_history=history,
            docs=self.docs,
            doc_embeddings=doc_vecs,
            encode_fn=fake_encode,
            threshold=0.35,
        )
        self.assertTrue(is_relevant)
        self.assertGreaterEqual(best_sim, 0.35)
        cited_files = {r["doc"]["source_file"] for r in results}
        self.assertIn("03_triage_and_red_flag_protocols.txt", cited_files)

        # Out-of-scope Mumbai MRI query should fail threshold
        _, mumbai_relevant, mumbai_sim = retrieve_top_k_union(
            current_query="Does MediCare Clinic have an MRI center in Mumbai?",
            chat_history=[{"role": "user", "content": "Does MediCare Clinic have an MRI center in Mumbai?"}],
            docs=self.docs,
            doc_embeddings=doc_vecs,
            encode_fn=fake_encode,
            threshold=0.35,
        )
        self.assertFalse(mumbai_relevant)
        self.assertEqual(mumbai_sim, 0.0)

    def test_system_prompt_contains_refusal_and_clinical_guardrails(self):
        prompt = build_clinical_system_prompt("Sample medical chunk")
        self.assertIn(REFUSAL_MESSAGE, prompt)
        self.assertIn("do NOT diagnose conditions", prompt)
        self.assertIn("Sample medical chunk", prompt)


if __name__ == "__main__":
    unittest.main()
