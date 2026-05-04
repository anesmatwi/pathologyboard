import json
import random
import requests
import os
import re
from tqdm import tqdm
from dotenv import load_dotenv

# Load variables from the .env file
load_dotenv()

# --- CONFIGURATION ---
INPUT_FILE = "dataset_v4_minicpm/pathology_atlas_NORMALIZED.jsonl"
OUTPUT_FILE = "biomistral_resident_final_v2.json"
CHECKPOINT_FILE = "biomistral_resident_checkpoint_v2.jsonl"
DEBUG_REJECT_FILE = "debug_rejected_v2.jsonl"

OLLAMA_URL = os.getenv("BRAIN_URL", "http://127.0.0.1:80/api/generate")
MODEL_WORKER = "mistral-nemo" 

# --- LAYER 1 & 2 FILTERS (Unchanged) ---
GARBAGE_KEYWORDS = [
    "collage", "artistic representation", "illustration", "diagram",
    "book cover", "no visible stains", "unable to diagnose", 
    "cannot be made", "no apparent abnormalities", "gross pathology",
    "schematic", "drawing", "flowchart", "low magnification"
]

def is_garbage_text(text):
    t = text.lower()
    for kw in GARBAGE_KEYWORDS:
        if kw in t: return True, kw
    if len(text) < 40: return True, "too_short"
    return False, ""

def is_valid_diagnosis(diag):
    if not diag: return False
    d = diag.strip()
    d_lower = d.lower()
    if len(d) < 3 or len(d) > 80: return False
    if d_lower in ["error parsing json", "diagnosis", "unknown", "none", "null"]: return False
    if re.search(r'\bpage\b', d_lower) or re.search(r'\bfigure\b', d_lower) or re.search(r'\btable\b', d_lower): return False
    if "json" in d_lower or "traceback" in d_lower: return False
    return True

# --- NEW PROMPTS ---
TRANSLATOR_PROMPT = """
Task: Convert the visual description into a JSON Pathology Object.
Input: "{desc}"

Mapping Rules:
- Summarize architecture, cells, and nuclei into short strings.
- If a feature is not mentioned, use "Not described".

Output Format (JSON Only):
{{
  "architecture": "...",
  "cells": "...",
  "nuclei": "...",
  "stroma": "...",
  "location": "Not described"
}}
"""

ORGAN_PROMPT = """
What is the primary anatomical organ or tissue site for the disease "{diag}"? 
Reply with ONLY the name of the organ (e.g., Prostate, Lung, Breast, Liver, Bone). Do not write sentences.
"""

CONTRASTIVE_PROMPT = """
Task: Explain the diagnostic difference.
Scenario: True Diagnosis is "{true_diag}". False Diagnosis is "{false_diag}". Anatomical Site: "{organ}".
Evidence: {features}

Write ONE sentence starting with "No."
Format exactly like this: "No, given the anatomical location in the {organ}, the presence of [Specific Feature] is characteristic of {true_diag}, distinguishing it from {false_diag}."
"""

# --- UTILS & API FUNCTIONS ---
def clean_json_response(text):
    text = re.sub(r'```json', '', text)
    text = re.sub(r'```', '', text)
    start = text.find('{')
    end = text.rfind('}') + 1
    if start == -1 or end == 0: return None
    try: return json.loads(text[start:end])
    except: return None

def ask_nemo_translate(desc):
    payload = {"model": MODEL_WORKER, "prompt": TRANSLATOR_PROMPT.format(desc=desc), "format": "json", "stream": False, "options": {"temperature": 0.1}}
    try: return clean_json_response(requests.post(OLLAMA_URL, json=payload, timeout=30).json()['response'])
    except: return None

def ask_nemo_organ(diag):
    payload = {"model": MODEL_WORKER, "prompt": ORGAN_PROMPT.format(diag=diag), "stream": False, "options": {"temperature": 0.1}}
    try: return requests.post(OLLAMA_URL, json=payload, timeout=10).json()['response'].strip().upper()
    except: return "UNKNOWN"

def ask_nemo_defense(visual_json, true_diag, fake_diag, organ):
    features = f"Architecture: {visual_json.get('architecture')}, Cells: {visual_json.get('cells')}"
    payload = {"model": MODEL_WORKER, "prompt": CONTRASTIVE_PROMPT.format(features=features, true_diag=true_diag, false_diag=fake_diag, organ=organ), "stream": False, "options": {"temperature": 0.3}}
    try: return requests.post(OLLAMA_URL, json=payload, timeout=20).json()['response'].strip()
    except: return None

def flatten_json_to_tags(j, override_location=None):
    loc = override_location if override_location else j.get('location', 'Not described')
    return f"""[ARCHITECTURE]: {j.get('architecture', 'Not described')}
[CELLS]: {j.get('cells', 'Not described')}
[NUCLEI]: {j.get('nuclei', 'Not described')}
[STROMA]: {j.get('stroma', 'Not described')}
[LOCATION]: {loc}"""

# --- MAIN EXECUTION ---
print(f"🚀 Initializing V5 Generation (Location-Aware & Adversarial)...")

all_entries, all_diagnoses = [], []
with open(INPUT_FILE, 'r') as f:
    for line in f:
        if not line.strip(): continue
        try:
            e = json.loads(line)
            raw_diag = e.get('diagnosis', '')
            if is_valid_diagnosis(raw_diag):
                e['diagnosis'] = raw_diag.strip() 
                all_entries.append(e)
                all_diagnoses.append(e['diagnosis'])
        except: pass

unique_diagnoses = list(set(all_diagnoses))
processed_inputs = set()

if os.path.exists(CHECKPOINT_FILE):
    with open(CHECKPOINT_FILE, 'r') as f:
        for line in f:
            if "Translate" in line:
                try: processed_inputs.add(json.loads(line)['input'])
                except: pass

stats = {"pass": 0, "fail": 0, "garbage": 0, "adversarial": 0}
common_organs = ["LUNG", "BREAST", "PROSTATE", "LIVER", "COLON", "KIDNEY", "BRAIN", "SKIN"]

with open(CHECKPOINT_FILE, 'a') as f_out, open(DEBUG_REJECT_FILE, 'a') as f_rej:
    pbar = tqdm(all_entries)
    
    for entry in pbar:
        raw_desc = entry.get('llava_desc', '')
        true_diag = entry['diagnosis']
        
        if raw_desc in processed_inputs: continue
        
        is_junk, reason = is_garbage_text(raw_desc)
        if is_junk:
            stats["garbage"] += 1
            # Add this line back so it actually outputs the rejected logs!
            f_rej.write(json.dumps({"desc": raw_desc[:50], "reason": f"TEXT_FILTER: {reason}"}) + "\n")
            continue
        # A. TRANSLATE
        structured = ask_nemo_translate(raw_desc)
        if not structured or (structured.get('architecture') == "Not described" and structured.get('cells') == "Not described"):
            stats["fail"] += 1
            f_rej.write(json.dumps({"desc": raw_desc[:50], "reason": "EMPTY_TAGS"}) + "\n")
            continue
        
        # B. GET TRUE ORGAN
        organ = ask_nemo_organ(true_diag)
        
        # PAIR 1: Translation Task
        tag_text_standard = flatten_json_to_tags(structured, override_location="Not described")
        f_out.write(json.dumps({
            "instruction": "Translate this visual description into structured pathological terms.",
            "input": raw_desc,
            "output": tag_text_standard
        }) + "\n")
        
        # PAIR 2: Location-Anchored Diagnosis
        fake_diag = random.choice(unique_diagnoses)
        while fake_diag == true_diag: fake_diag = random.choice(unique_diagnoses)
        
        tag_text_anchored = flatten_json_to_tags(structured, override_location=organ)
        defense = ask_nemo_defense(structured, true_diag, fake_diag, organ)
        
        if defense:
            f_out.write(json.dumps({
                "instruction": f"Based on the visual findings, could this be {fake_diag}?",
                "input": tag_text_anchored,
                "output": defense
            }) + "\n")
        
        # PAIR 3: Adversarial Trap (20% chance)
        if random.random() < 0.20 and organ != "UNKNOWN":
            wrong_organ = random.choice([o for o in common_organs if o != organ])
            tag_text_adversarial = flatten_json_to_tags(structured, override_location=wrong_organ)
            
            f_out.write(json.dumps({
                "instruction": f"Based on the visual findings, could this be {true_diag}?",
                "input": tag_text_adversarial,
                "output": f"No. While the visual features strongly resemble {true_diag}, the anatomical location in the {wrong_organ} makes this highly unlikely. You must evaluate diseases specific to the {wrong_organ}."
            }) + "\n")
            stats["adversarial"] += 1
        
        f_out.flush()
        stats["pass"] += 1
        pbar.set_description(f"✅{stats['pass']} 🛡️Adv:{stats['adversarial']}")

# 3. FINALIZE
final_data = []
with open(CHECKPOINT_FILE, 'r') as f:
    for line in f:
        if line.strip(): final_data.append(json.loads(line))

with open(OUTPUT_FILE, 'w') as f:
    json.dump(final_data, f, indent=2)

print(f"\n✅ DONE. Cleaned & Enriched Location-Aware Dataset: {len(final_data)} pairs.")
