import json
import os
import shutil
import re

# --- CONFIGURATION ---
# UPDATE THIS to match your new process_library output folder
DATASET_DIR = "dataset_v4_minicpm" 

# Paths
ACCEPTED_DIR = os.path.join(DATASET_DIR, "images")
REJECTED_DIR = os.path.join(DATASET_DIR, "rejected")
RAW_DB = os.path.join(DATASET_DIR, "pathology_atlas.jsonl")
REJECTED_DB = os.path.join(DATASET_DIR, "rejected_images.jsonl")
FINAL_DB = os.path.join(DATASET_DIR, "pathology_atlas_FINAL.jsonl")
QUARANTINE_DB = os.path.join(DATASET_DIR, "quarantine.jsonl")

# --- PHASE 1: RESURRECTION ---
def is_actually_histology(model_response):
    """
    Decides if a rejected image should be saved.
    Works for both Llama 3.2 and MiniCPM-V outputs.
    """
    if not model_response: return False
    resp = model_response.upper().strip()
    
    # 1. Explicit Tag
    if "HISTOLOGY: YES" in resp: return True
    
    # 2. Bullet Point Rescue
    # MiniCPM uses dashes (-) more often than asterisks (*)
    strong_keywords = ["CELLS", "TISSUE", "STAIN", "NUCLEI", "CYTOPLASM", "EPITHELIUM"]
    has_keywords = any(k in resp for k in strong_keywords)
    has_bullets = "*" in resp or "-" in resp
    
    if has_keywords and has_bullets:
        return True
        
    return False

def run_resurrection():
    print(f"🧟 PHASE 1: Scanning {REJECTED_DB} for false negatives...")
    
    if not os.path.exists(REJECTED_DB):
        print("   No rejected database found. Skipping.")
        return 0

    resurrected_count = 0
    remaining_rejects = []
    
    # Read rejected lines
    with open(REJECTED_DB, 'r') as f:
        lines = f.readlines()

    # Append valid ones to RAW_DB
    with open(RAW_DB, 'a') as f_out:
        for line in lines:
            if not line.strip(): continue
            try:
                entry = json.loads(line)
                filename = entry['file']
                src_path = os.path.join(REJECTED_DIR, filename)
                dst_path = os.path.join(ACCEPTED_DIR, filename)
                
                # Check 1: Is it actually histology?
                if is_actually_histology(entry.get('reason_raw', '')):
                    
                    # Check 2: Does the file exist?
                    if os.path.exists(src_path):
                        # Move image back to accepted folder
                        shutil.move(src_path, dst_path)
                        
                        # Create a valid DB entry
                        new_entry = {
                            "file": filename,
                            "book": entry.get('book', 'Unknown'),
                            "page": entry.get('page', 0),
                            "type": "single_image", 
                            "is_collage": False,
                            "llava_desc": entry.get('reason_raw', ''),
                            "page_context": entry.get('page_context', ''),
                            "diagnosis": "Resurrected (MiniCPM)",
                            "microscopic_features": [],
                            "stain": "Unknown"
                        }
                        f_out.write(json.dumps(new_entry) + "\n")
                        resurrected_count += 1
                        print(f"  ✨ Resurrected: {filename}")
                    else:
                        pass 
                else:
                    remaining_rejects.append(line)
            except Exception as e:
                remaining_rejects.append(line)

    # Rewrite the rejected DB without the resurrected items
    with open(REJECTED_DB, 'w') as f:
        for line in remaining_rejects:
            f.write(line)
            
    print(f"   Done. Resurrected {resurrected_count} images.")
    return resurrected_count

# --- PHASE 2: CLEANING & LOOP DETECTION ---

def detect_loops(text):
    """
    Universal Loop Detector.
    Catches any phrase >15 chars that repeats 3x.
    """
    if not text: return False, ""
    
    # Regex for consecutive repeats
    repeats = re.search(r'(.{15,})\1\1', text)
    if repeats:
        return True, "Looping Text Detected"

    # MiniCPM is usually good, but just in case:
    if text.lower().count("the image shows") > 4:
        return True, "Repetitive Phrasing"
        
    return False, ""

def clean_vision_text(text):
    """
    Strips the 'HISTOLOGY: YES' tags for the dashboard.
    """
    if not text: return ""
    
    # Remove tags
    text = text.replace("HISTOLOGY: YES", "").replace("HISTOLOGY: NO", "")
    text = text.replace("COLLAGE: YES", "").replace("COLLAGE: NO", "")
    
    # Remove "DESC:" header
    if "DESC:" in text:
        text = text.split("DESC:")[1]
    
    # MiniCPM sometimes adds "Here is..." logic which we want to strip
    if "Here is the analysis" in text:
        text = text.replace("Here is the analysis", "")

    return text.strip()

def run_cleaning():
    print("🧹 PHASE 2: Scrubbing MiniCPM Dataset...")
    valid_count = 0
    quarantine_count = 0
    
    # Open files
    with open(RAW_DB, 'r') as fin, \
         open(FINAL_DB, 'w') as fgood, \
         open(QUARANTINE_DB, 'w') as fbad:
        
        for line in fin:
            if not line.strip(): continue
            try:
                entry = json.loads(line)
            except: continue

            reasons = []
            
            # 1. Clean the Description
            entry['llava_desc'] = clean_vision_text(entry.get('llava_desc', ''))
            
            # 2. Loop Check
            is_loop, loop_msg = detect_loops(entry['llava_desc'])
            if is_loop: reasons.append(loop_msg)
            
            # 3. Context & Diagnosis Check (Standard)
            if len(entry.get('page_context', '')) < 50: reasons.append("Context too short")
            
            diag = str(entry.get('diagnosis', '')).lower()
            if "not specified" in diag or diag in ["yes", "no", "unknown"]:
                reasons.append("Weak Diagnosis")

            # 4. Route to Gold Standard or Quarantine
            if reasons:
                entry['quarantine_reasons'] = reasons
                fbad.write(json.dumps(entry) + "\n")
                quarantine_count += 1
            else:
                fgood.write(json.dumps(entry) + "\n")
                valid_count += 1
                
    print(f"   💎 Final Valid Entries: {valid_count}")
    print(f"   ☣️  Quarantined Entries: {quarantine_count}")
    print(f"   📂 Output saved to: {FINAL_DB}")

if __name__ == "__main__":
    print("="*40)
    print("   DATASET FINALIZER v5.0 (MiniCPM Edition)")
    print("="*40)
    run_resurrection()
    run_cleaning()
    print("="*40)
