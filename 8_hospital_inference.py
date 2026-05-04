import os
import requests
import base64
import argparse
import sys
import time
from dotenv import load_dotenv

# Load variables from the .env file
load_dotenv()

# --- CONFIGURATION ---
# Fetch from environment, with a fallback default just in case
WORKER_URL = os.getenv("WORKER_URL", "http://127.0.0.1:80/api/generate")
BRAIN_URL  = os.getenv("BRAIN_URL", "http://127.0.0.1:80/api/generate")

MODEL_DIFFERENTIAL = os.getenv("MODEL_DIFFERENTIAL", "deepseek-r1:8b")
MODEL_STUDENT      = os.getenv("MODEL_STUDENT", "minicpm-v")
MODEL_RESIDENT     = os.getenv("MODEL_RESIDENT", "nemo-resident-v2")
MODEL_ATTENDING    = os.getenv("MODEL_ATTENDING", "hf.co/bartowski/DeepSeek-R1-Distill-Qwen-14B-GGUF:Q6_K")

# --- 1. STUDENT (MiniCPM-V on Worker Pod) ---
def student_examine(image_path):
    """STAGE 1: VISUAL SCAN. Extracts raw morphology from the slide."""
    print(f"👀 Student is scanning {os.path.basename(image_path)} on Worker Pod...")
    
    if not os.path.exists(image_path):
        print(f"❌ Error: Image not found at {image_path}")
        return None

    with open(image_path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode('utf-8')

    prompt = """
    Perform a comprehensive, objective visual examination of this H&E stained histology slide. 
    Act as a highly observant pathology assistant. Do not diagnose. Describe the morphology using standard pathological terminology.

    1. [ARCHITECTURE & GROWTH PATTERN]: How are the cells arranged?
    2. [CYTOLOGY & CYTOPLASM]: Describe the cell shapes and cytoplasm.
    3. [NUCLEI]: Describe the nuclear features.
    4. [STROMA & MICROENVIRONMENT]: Describe the supporting tissue.
    5. [BACKGROUND & EXTRACELLULAR]: Describe any additional material in the background.
    """

    payload = {
        "model": MODEL_STUDENT, 
        "prompt": prompt, 
        "images": [b64],
        "stream": False, 
        "keep_alive": 0, # Free the 4060 VRAM immediately
        "options": {"temperature": 0.0}
    }
    
    try:
        r = requests.post(WORKER_URL, json=payload, timeout=60)
        r.raise_for_status()
        return r.json()['response']
    except Exception as e:
        print(f"❌ Student Failed: {e}")
        return None

# --- 2. RESIDENT TRANSLATOR (Nemo on Brain Pod) ---
def resident_translate(raw_desc):
    """STAGE 2: TAG EXTRACTION. Converts raw text to structured JSON."""
    print(f"📝 Resident is loading on Brain Pod to extract tags...")
    
    instruction = "Translate this visual description into structured pathological terms."
    
    prompt = f"""Below is an instruction that describes a task, paired with an input that provides further context. Write a response that appropriately completes the request.

### Instruction:
{instruction}

### Input:
{raw_desc}

### Response:
"""
    
    payload = {
        "model": MODEL_RESIDENT, 
        "prompt": prompt, 
        "stream": False,
        "keep_alive": "5m", 
        "options": {"temperature": 0.1, "stop": ["### Instruction:", "### Input:"]}
    }
    
    try:
        start_time = time.time()
        r = requests.post(BRAIN_URL, json=payload, timeout=120)
        r.raise_for_status()
        print(f"   (Resident finished translation in {time.time() - start_time:.1f}s)")
        return r.json()['response'].strip()
    except Exception as e:
        print(f"❌ Resident Translation Failed: {e}")
        return None

# --- 3. INFORMED TRIAGE (DeepSeek-R1 on Worker Pod) ---
def generate_differential(history, location, resident_tags):
    """STAGE 3: INFORMED TRIAGE. Guesses the top 3 diseases using history AND visual tags."""
    print(f"👨‍⚕️ Triage is loading on Worker Pod to generate an informed differential diagnosis...")
    
    prompt = f"""
    You are a Triage Pathologist.
    [CLINICAL HISTORY]: {history}
    [ANATOMICAL LOCATION]: {location}
    [OBJECTIVE VISUAL FINDINGS]:
    {resident_tags}
    
    TASK: Provide a differential diagnosis of the 3 most likely pathological conditions.
    
    CRITICAL OUTPUT INSTRUCTIONS:
    - You MUST output a SINGLE LINE of text.
    - Provide EXACTLY 3 disease names, separated ONLY by commas.
    - NO numbers. NO bullet points. NO markdown. NO explanations. NO introductory text.
    - Correct Example: Osteosarcoma, Ewing Sarcoma, Chondrosarcoma
    - EPIDEMIOLOGICAL BASE RATES: You must strongly weight the clinical history. Do not exclude common, highly probable diseases (e.g., Squamous Cell Carcinoma in an older smoker) unless the visual findings absolutely and definitively rule them out.
    """
    
    payload = {
        "model": MODEL_DIFFERENTIAL, 
        "prompt": prompt, 
        "stream": False,
        "keep_alive": 0, 
        "options": {"temperature": 0.4}
    }
    
    try:
        r = requests.post(WORKER_URL, json=payload, timeout=120)
        r.raise_for_status()
        raw_text = r.json()['response']
        
        if "</think>" in raw_text:
            clean_list = raw_text.split("</think>")[1].strip()
        else:
            clean_list = raw_text.strip()
            
        diseases = [d.strip() for d in clean_list.split(",")]
        return diseases[:3] 
    except Exception as e:
        print(f"❌ Triage Differential Failed: {e}")
        return ["Benign artifact", "Malignant neoplasm", "Inflammatory process"]

# --- 4. JUNIOR RESIDENT CROSS-EXAMINATION (Nemo on Brain Pod) ---
def resident_cross_examine(tags, location, champion_disease, decoy_disease):
    """STAGE 4: PAIRWISE DEBATE. Forces the model to justify Champion over Decoy."""
    
    instruction = f"Based on the visual findings, could this be {decoy_disease}?"
    
    clean_tags = tags.replace("[LOCATION]: Not described", "").replace("[LOCATION]: None", "").strip()
    trained_tags = f"[LOCATION]: {location}\n{clean_tags}"
    
    prefill_response = f"No, given the anatomical location and visual features, it is characteristic of {champion_disease}, distinguishing it from {decoy_disease}. "
    
    prompt = f"""Below is an instruction that describes a task, paired with an input that provides further context. Write a response that appropriately completes the request.

### Instruction:
{instruction}

### Input:
{trained_tags}

### Response:
{prefill_response}"""

    payload = {
        "model": MODEL_RESIDENT, 
        "prompt": prompt, 
        "stream": False,
        "keep_alive": "5m", 
        "options": {"temperature": 0.0} 
    }

    try:
        r = requests.post(BRAIN_URL, json=payload, timeout=120)
        return prefill_response + r.json()['response'].strip()
    except:
        return "Unable to formulate cross-examination."

# --- 5. ATTENDING / JUDGE (DeepSeek-14B on Brain Pod) ---
def attending_report(resident_tags, debate_transcript, history):
    """STAGE 5: TUMOR BOARD JUDGE & FINAL REPORT (WITH ESCAPE HATCH)."""
    print(f"\n👨‍⚕️ Senior Attending (14B) is loading on Brain Pod to review the Cross-Examination...")
    
    synthesis_prompt = f"""
    You are a Senior Pathologist. Your three junior residents have just conducted a pairwise cross-examination of three potential diagnoses. Each resident argued for their specific disease against the other two.
    
    [CLINICAL HISTORY]: {history}
    
    [OBJECTIVE VISUAL FINDINGS]:
    {resident_tags}
    
    [TUMOR BOARD CROSS-EXAMINATION TRANSCRIPT]:
    {debate_transcript}
    
    TASK: 
    1. Act as the Judge. Evaluate the pathological logic used by the junior residents in their pairwise comparisons against the objective visual findings.
    2. Select the single most accurate diagnosis. 
    ***CRITICAL ESCAPE HATCH***: If the objective visual findings fundamentally contradict ALL THREE of the debated diagnoses, you MUST reject the junior residents' arguments entirely. Do not force a fit. Provide the true diagnosis based strictly on the visual findings and clinical history.
    3. Write the final pathology report.
    
    STRICT OUTPUT CONSTRAINTS:
    - You MUST use the exact three headers below.
    - DO NOT include any introductory or concluding conversational text.
    
    ## MICROSCOPIC DESCRIPTION
    (Synthesize a professional paragraph from the visual findings)
    
    ## FINAL DIAGNOSIS
    (State only the specific disease entity you selected. If using the escape hatch, state your new diagnosis here.)
    
    ## COMMENT
    (Write a cohesive final comment. Explicitly evaluate the pairwise debate: state whose cross-examination was clinically correct and why the other arguments fell apart. IF you used the escape hatch, explicitly state that all three residents were wrong, explain why their diagnoses do not match the visual evidence, and justify your new, independent diagnosis.)
    """
    
    payload = {
        "model": MODEL_ATTENDING, 
        "prompt": synthesis_prompt, 
        "stream": False,
        "keep_alive": 0, # Clear VRAM when done
        "options": {"temperature": 0.3}
    }
    
    try:
        r = requests.post(BRAIN_URL, json=payload, timeout=180)
        r.raise_for_status()
        final_text = r.json()['response']
        
        if "</think>" in final_text:
            return final_text.split("</think>")[1].strip()
        return final_text
    except Exception as e:
        print(f"❌ Attending Failed: {e}")
        return "Consultation Failed."

# --- MAIN EXECUTION ---
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="AI Pathology Pipeline (Informed Pairwise Tumor Board)")
    parser.add_argument("image", help="Path to the histology image file")
    parser.add_argument("--history", default="Unknown", help="Patient clinical history")
    parser.add_argument("--location", default="Unknown", help="Anatomical site of the biopsy")
    
    args = parser.parse_args()
    
    print("\n" + "="*60)
    print(f"🏥 HOSPITAL PIPELINE STARTED (INFORMED TRIAGE)")
    print(f"📁 Image: {args.image}")
    print(f"📋 History: {args.history}")
    print(f"📍 Location: {args.location}")
    print("="*60 + "\n")
    
    # STAGE 1: VISUAL SCAN (Worker Pod)
    raw_desc = student_examine(args.image)
    if not raw_desc: sys.exit(1)
    
    # STAGE 2: RESIDENT TAG EXTRACTION (Brain Pod)
    resident_tags = resident_translate(raw_desc)
    if not resident_tags: sys.exit(1)
    print(f"\n--- 📝 OBJECTIVE TAGS ---\n{resident_tags}\n")
    
    # STAGE 3: INFORMED TRIAGE (Worker Pod)
    differential_list = generate_differential(args.history, args.location, resident_tags)
    print(f"\n--- 👨‍⚕️ INFORMED TRIAGE DIFFERENTIAL ---")
    for i, disease in enumerate(differential_list):
        print(f"{i+1}. {disease}")
    
    # STAGE 4: PAIRWISE DEBATE LOOP (Brain Pod)
    print(f"\n🗣️ Tumor Board is convening. Residents are beginning pairwise cross-examination...")
    resident_names = ["Dr. Alpha", "Dr. Beta", "Dr. Gamma"]
    debate_transcript = ""
    
    for i, champion_disease in enumerate(differential_list):
        name = resident_names[i % len(resident_names)]
        debate_transcript += f"### {name} argues FOR [{champion_disease}] ###\n"
        
        for decoy_disease in differential_list:
            if champion_disease == decoy_disease:
                continue 
                
            print(f"   {name} is defending {champion_disease} against {decoy_disease}...")
            opinion = resident_cross_examine(resident_tags, args.location, champion_disease, decoy_disease)
            debate_transcript += f"- Vs. {decoy_disease}: {opinion}\n"
            
        debate_transcript += "\n"
        
    print(f"\n--- 🗣️ TUMOR BOARD DEBATE TRANSCRIPT ---\n{debate_transcript.strip()}\n")

    # Manually Unload Nemo before the final 14B DeepSeek call to free VRAM
    requests.post(BRAIN_URL, json={"model": MODEL_RESIDENT, "keep_alive": 0})

    # STAGE 5: FINAL REPORT (Brain Pod)
    final_report = attending_report(resident_tags, debate_transcript, args.history)
    
    print("\n" + "="*30 + " FINAL PATHOLOGY REPORT " + "="*30)
    print(final_report)
    print("="*84)
