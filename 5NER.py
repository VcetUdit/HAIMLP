import spacy

# Load biomedical NER model
nlp = spacy.load("en_ner_bc5cdr_md")

# Example medical text
text = """
Patient Name: John Doe
Age: 47
Sex: Male
Diagnosis: Type 2 Diabetes Mellitus, Hypertension
Medications: Metformin 500mg, Lisinopril 10mg
Symptoms: Frequent urination, Increased thirst, Fatigue
Procedure: Blood test, MRI scan
"""

# Extract entities
doc = nlp(text)
diseases = [ent.text for ent in doc.ents if ent.label_ == "DISEASE"]
drugs = [ent.text for ent in doc.ents if ent.label_ == "CHEMICAL"]

print("\n--- Extracted Medical Entities ---")
print("Diseases :", diseases)
print("Drugs    :", drugs)

# Simple keyword-based symptom & procedure detection
import re
symptoms = re.findall(r"Frequent urination|Increased thirst|Fatigue", text, re.I)
procedures = re.findall(r"Blood test|MRI scan", text, re.I)
demographic = ["John Doe", "47", "Male"]

print("\n--- Categorized Entities ---")
print("Symptoms  :", symptoms)
print("Procedures:", procedures)
print("Demographic:", demographic)


#python3.10 -m venv spacy_env
#spacy_env\Scripts\activate
#pip install spacy
#python -m spacy download en_core_web_sm
