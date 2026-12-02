# MediCare Community Clinic — Medical RAG Assistant

A lightweight, strictly grounded Medical Retrieval-Augmented Generation (RAG) chatbot inspired by [nayePankhRAG](https://github.com/dhruvikaabansal/nayePankhRAG.git), adapted for a clinical and patient-support setting with medical safety guardrails.

---

### How RAG Works in 3 Sentences
Retrieval-Augmented Generation (RAG) grounds LLM answers by retrieving relevant excerpts from a verified local medical document library before generating a response. When a user asks a question, the system embeds the query locally and finds the closest paragraphs in the clinic's knowledge base using cosine similarity. Only those retrieved chunks are passed to the LLM under strict clinical instructions, forcing it to cite verified records or honestly refuse when information is absent.

---

### RAG Pipeline & Safety Guardrails
1. **Document Loading & Chunking (`rag_engine.py`)**: Reads `0*.txt` files from `knowledge_base/`, extracts `[SOURCE: REAL ...]` vs `[SOURCE: SYNTHETIC ...]` provenance tags, strips metadata headers, and splits into focused paragraph/section chunks.
2. **Local Vector Embeddings (`all-MiniLM-L6-v2`)**: Generates embeddings locally via `sentence-transformers` on CPU and caches them in memory using `@st.cache_resource` and `@st.cache_data`.
3. **Union Semantic Search**: Computes NumPy cosine similarity for both the current query and a history-combined query (`previous_user_turn + current_query`) so follow-up questions (e.g., *"that crisis level"*) resolve accurately.
4. **Medical Safety & Double-Guardrail Refusal**:
   - **Disclaimer Banner**: Clearly states the assistant is informational only and not a substitute for professional diagnosis or emergency care.
   - **Emergency Red-Flag Detection**: Automatically surfaces an urgent emergency care notice if the user mentions acute red-flag symptoms (e.g., chest pain, shortness of breath, stroke signs).
   - **Pre-LLM Similarity Threshold**: Refuses immediately with `I couldn't find that in MediCare Clinic's verified medical records or guidelines.` if the best similarity score falls below the configurable threshold.
   - **Strict Clinical System Prompt + Post-LLM Check**: Calls Groq (`openai/gpt-oss-20b` by default, configurable in the sidebar, `temperature=0.0`) using only the retrieved chunks and the last 3 conversation turns, forbidding diagnosis, prescribing, or external speculation.

---

### Knowledge Base Provenance

| Document Name | Type | Description |
| :--- | :--- | :--- |
| `01_clinical_reference_vitals_and_first_aid.txt` | **Real** | Standard adult vital signs, AHA/ACC blood pressure stages, heart attack & FAST stroke warning signs, and ORS hydration guidance. |
| `02_patient_faq_and_appointments.txt` | **Synthetic** | MediCare Community Clinic hours, walk-in slots, teleconsultation policy, refills, and billing info. |
| `03_triage_and_red_flag_protocols.txt` | **Synthetic** | Internal nurse triage protocol, emergency transfer triggers, hypertensive crisis escalation steps, and pediatric fever rules. |
| `04_lab_prep_and_medication_safety.txt` | **Synthetic** | Lipid/glucose fasting instructions, thyroid panel biotin hold, insulin storage, and NSAID/acetaminophen precautions. |
| `05_community_health_camp_2025_report.txt` | **Synthetic** | 2025 Healthy Bengaluru Screening Drive report (1,420 adults screened, HbA1c & BP findings, chronic care follow-up track). |

---

### How to Run

1. Create and activate the virtual environment, then install dependencies:
   ```powershell
   python -m venv .venv
   .venv\Scripts\pip.exe install -r requirements.txt
   ```
2. Set your Groq API key in `.env` (see `.env.example`):
   ```env
   GROQ_API_KEY=gsk_your_key_here
   ```
   *(Or enter your key directly in the Streamlit sidebar at runtime.)*
3. Launch the Streamlit app:
   ```powershell
   .venv\Scripts\streamlit.exe run app.py
   ```
4. Run the automated unit tests:
   ```powershell
   .venv\Scripts\python.exe -m unittest discover -s tests -v
   ```
5. Run the 30-question evaluation harness (`eval/run_eval.py`):
   ```powershell
   .venv\Scripts\python.exe eval\run_eval.py
   ```
   Evaluated on 30 queries (15 answerable incl. multi-turn follow-ups, 10 out-of-scope, 5 red-flag emergency) over the controlled 5-document corpus using `openai/gpt-oss-20b`: **100.0% retrieval hit@3**, **100.0% end-to-end grounded accuracy**, **100.0% correct refusals**, and **100.0% red-flag emergency detection** (see `eval/eval_results.json`).
