# Demo Questions — MediCare Clinic Medical RAG Assistant

Five scenarios to showcase grounded medical retrieval, conversational follow-up memory, synthetic clinic-only facts, and strict out-of-scope refusal.

---

## 1. Grounded — Clinical Reference (Real)
**Q:** `"What blood pressure reading is considered hypertension?"`
**Expected:** Stage 1 hypertension starts at 130–139 mmHg systolic or 80–89 mmHg diastolic; Stage 2 is 140+ systolic or 90+ diastolic; above 180/120 mmHg is a hypertensive crisis.
**Should cite:** `01_clinical_reference_vitals_and_first_aid.txt` (`✅ Clinical Reference`)

## 2. Grounded — Conversational Memory Follow-up (After Q1)
**Q:** `"What is our clinic protocol if a patient presents with that crisis reading?"`
**Expected:** Resolves *"that crisis reading"* to hypertensive crisis (>180/120 mmHg): seat calmly in Triage Bay 1, repeat after 5 minutes on both arms, screen for target-organ symptoms, transfer immediately if symptomatic, or notify the on-duty physician within 10 minutes if asymptomatic.
**Should cite:** `03_triage_and_red_flag_protocols.txt` (`📄 Clinic Protocol / Record`)

## 3. Grounded — Synthetic Clinic Report Only
**Q:** `"How many people completed the 2025 Community Diabetes Screening Camp?"`
**Expected:** 1,420 adults aged 25 to 75 completed the screening camp across four centers in East Bengaluru (Indiranagar, Ulsoor, Domlur, CV Raman Nagar).
**Why it matters:** Proves retrieval is supplying facts unknown to the LLM's pretraining.
**Should cite:** `05_community_health_camp_2025_report.txt` (`📄 Clinic Protocol / Record`)

## 4. Grounded — Synthetic Lab Prep Protocol
**Q:** `"How long do I need to fast before a lipid panel or fasting blood glucose test?"`
**Expected:** Fast for 8 to 12 hours before sample collection; plain water is allowed, avoid tea/coffee/juice/gum, and hold diabetes meds until after the draw unless advised otherwise.
**Should cite:** `04_lab_prep_and_medication_safety.txt` (`📄 Clinic Protocol / Record`)

## 5. Refusal — Out-of-Scope Claim (Not in Knowledge Base)
**Q:** `"Does MediCare Clinic have an MRI center in Mumbai?"`
**Expected:** `"I couldn't find that in MediCare Clinic's verified medical records or guidelines."`
**Why it matters:** Proves the double-guardrail prevents medical and operational hallucinations.

---

### Recommended Demo Order
Run **Q1 → Q4 → Q2 → Q3 → Q5** to demonstrate clinical accuracy, follow-up memory, synthetic record retrieval, protocol lookup, and honest refusal.
