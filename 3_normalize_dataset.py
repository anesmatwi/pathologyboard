import json
import requests
import os
import re
from tqdm import tqdm
from dotenv import load_dotenv

# Load variables from the .env file
load_dotenv()

# --- CONFIGURATION ---
INPUT_FILE = "dataset_v4_minicpm/pathology_atlas_FINAL.jsonl"
OUTPUT_FILE = "dataset_v4_minicpm/pathology_atlas_NORMALIZED.jsonl"

# The Brain Node
BRAIN_URL = os.getenv("BRAIN_URL", "http://127.0.0.1:80/api/generate")
MODEL_BRAIN = "hf.co/bartowski/DeepSeek-R1-Distill-Qwen-14B-GGUF:Q6_K"

# --- 1. SMART RESUME LOGIC (The Fix) ---
def get_processed_files():
    """Reads the output file to find exactly which images we already finished."""
    processed = set()
    if not os.path.exists(OUTPUT_FILE):
        return processed
    
    print("   Scanning output file for completed entries...")
    with open(OUTPUT_FILE, 'r') as f:
        for line in f:
            try:
                if not line.strip(): continue
                data = json.loads(line)
                if 'file' in data:
                    processed.add(data['file'])
            except:
                continue
    return processed

# --- 2. GARBAGE COLLECTOR ---
def is_marketing_junk(entry):
    text = entry.get('page_context', '').lower()
    marketing_triggers = [
        "titles in the", "biopsy interpretation series", "apply promo code", 
        "visit www.", "isbn", "copyright", "contributors", "preface", 
        "unitedvrg", "all rights reserved", "printed in", "series editor",
        "save on these titles", "lww.com"
    ]
    if sum(1 for t in marketing_triggers if t in text) >= 2: return True
    diag = entry.get('diagnosis', '').lower()
    if any(x in diag for x in ["contents", "index", "preface", "unknown", "figure list"]): return True
    return False

# --- 3. DEEPSEEK UTILITIES ---
def extract_json_from_deepseek(text):
    if "<think>" in text and "</think>" in text:
        text = text.split("</think>")[1]
    try:
        start = text.find('{')
        end = text.rfind('}') + 1
        if start == -1 or end == 0: return None
        return json.loads(text[start:end])
    except:
        return None

def format_for_biomistral(json_data):
    template = [
        ("[ARCHITECTURE]", json_data.get("architecture")), 
        ("[CELLS]", json_data.get("cells")),
        ("[NUCLEI]", json_data.get("nuclei")),
        ("[CYTOPLASM]", json_data.get("cytoplasm")),
        ("[STROMA]", json_data.get("stroma"))
    ]
    lines = []
    for tag, value in template:
        if isinstance(value, list): clean_val = ", ".join([str(v) for v in value])
        elif isinstance(value, dict): clean_val = ", ".join([str(v) for v in value.values()])
        else: clean_val = str(value)
        
        clean_val = clean_val.strip().strip("[]{}'\"")
        if not clean_val or clean_val in ["...", "…"] or clean_val.lower() in ["none", "null", "n/a", "not described", ""]:
            clean_val = "Not described"
        lines.append(f"{tag}: {clean_val}")
    return "\n".join(lines)

def normalize_description_blind(raw_text):
    prompt = f"""
    Task: Convert this pathology description into structured JSON.
    
    RULES:
    1. Extract features into: architecture, cells, nuclei, cytoplasm, stroma.
    2. Values must be SIMPLE STRINGS (max 5 words). Do NOT use nested objects or lists.
    3. Use "Not described" ONLY if absolutely no information is present.
    4. NO INFERENCE. If the input doesn't say it, do not invent it.
    
    SYNONYM MAPPING:
    - "Irregular pattern" -> architecture: "Irregular"
    - "Glandular structure" -> architecture: "Glands"
    - "Stratified epithelium" -> architecture: "Stratified"
    - "Pink cytoplasm" -> cytoplasm: "Eosinophilic"
    - "Dark nuclei" -> nuclei: "Hyperchromatic"
    
    --- EXAMPLE 1 ---
    Input: "The image shows a section of tissue with spindle-shaped cells arranged in interlacing fascicles. The nuclei are cigar-shaped and the cytoplasm is eosinophilic."
    Response:
    {{
      "architecture": "Fascicles",
      "cells": "Spindle-shaped",
      "nuclei": "Cigar-shaped",
      "cytoplasm": "Eosinophilic",
      "stroma": "Not described"
    }}
    
    --- EXAMPLE 2 ---
    Input: "There are nests of polygonal cells with clear cytoplasm and distinct cell borders. The stroma is fibrous."
    Response:
    {{
      "architecture": "Nests",
      "cells": "Polygonal",
      "nuclei": "Not described",
      "cytoplasm": "Clear",
      "stroma": "Fibrous"
    }}
    
    --- REAL DATA ---
    Input: "{raw_text}"
    Response:
    """
    
    payload = {
        "model": MODEL_BRAIN, 
        "prompt": prompt, 
        "stream": False, 
        "format": "json", 
        "options": {"temperature": 0.0, "num_predict": 512}
    }
    
    try:
        response = requests.post(BRAIN_URL, json=payload).json()['response']
        return extract_json_from_deepseek(response)
    except KeyboardInterrupt:
        print("\n🛑 Force Stop.")
        exit()
    except:
        return None

# --- 4. MAIN EXECUTION ---
if not os.path.exists(INPUT_FILE):
    print(f"❌ Error: Could not find {INPUT_FILE}")
    exit()

# CHECK SMART RESUME
print(f"🔍 Analyzing previous progress...")
processed_files = get_processed_files()
print(f"   found {len(processed_files)} files already done.")

print(f"🚀 Starting Normalization (Appending to existing file)...")

stats = {"valid": 0, "junk": 0, "short": 0, "skipped_done": 0}

# Open in APPEND mode
with open(INPUT_FILE, 'r') as fin, open(OUTPUT_FILE, 'a') as fout:
    lines = fin.readlines()
    
    for line in tqdm(lines):
        if not line.strip(): continue
        entry = json.loads(line)
        
        # SKIP IF ALREADY DONE
        if entry.get('file') in processed_files:
            stats["skipped_done"] += 1
            continue
        
        # Standard Filters
        if len(entry.get('llava_desc', '')) < 25: 
            stats["short"] += 1
            continue

        if is_marketing_junk(entry):
            stats["junk"] += 1
            continue
            
        # Process
        result_json = normalize_description_blind(entry.get('llava_desc'))
        
        if result_json:
            vals = str(result_json.values()).lower()
            if "short value" in vals or "max 5 words" in vals:
                stats["junk"] += 1
                continue

            structured_text = format_for_biomistral(result_json)
            entry['structured_input'] = structured_text
            fout.write(json.dumps(entry) + "\n")
            fout.flush() # Save immediately
            stats["valid"] += 1
        else:
            stats["short"] += 1

print("="*40)
print(f"✅ Normalization Complete.")
print(f"   ⏭️  Skipped (Already Done): {stats['skipped_done']}")
print(f"   💎 Added New Valid Pairs:   {stats['valid']}")
print("="*40)
