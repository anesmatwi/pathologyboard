import fitz  # PyMuPDF
import os
import glob
import json
import requests
import base64
import re
import pytesseract
import cv2
import numpy as np
import subprocess
from PIL import Image
from io import BytesIO
from dotenv import load_dotenv

# Load variables from the .env file
load_dotenv()

# --- CONFIGURATION ---
INPUT_FOLDER = "./pathology_pdfs_fixed_names"
OUTPUT_DIR = "dataset_v4_minicpm"    
ACCEPTED_DB = "pathology_atlas.jsonl"
REJECTED_DB = "rejected_images.jsonl"
TEMP_DIR = "./temp_conversion"

# --- NODE CONFIGURATION ---
# 1. VISION (Worker Node - 8GB GPU) -> MiniCPM-V
OLLAMA_URL_VISION = os.getenv("WORKER_URL", "http://127.0.0.1:80/api/generate")
MODEL_VISION = "minicpm-v" 

# 2. LOGIC (Brain Node - 16GB GPU) -> DeepSeek 14B
OLLAMA_URL_LOGIC = os.getenv("BRAIN_URL", "http://127.0.0.1:80/api/generate")
MODEL_LOGIC = "hf.co/bartowski/DeepSeek-R1-Distill-Qwen-14B-GGUF:Q6_K" 

# Ensure directories exist
os.makedirs(f"{OUTPUT_DIR}/images", exist_ok=True)
os.makedirs(f"{OUTPUT_DIR}/rejected", exist_ok=True)
os.makedirs(TEMP_DIR, exist_ok=True)

# --- 1. HELPER FUNCTIONS ---
def convert_doc_to_pdf(doc_path):
    try:
        subprocess.run(['libreoffice', '--headless', '--convert-to', 'pdf', '--outdir', TEMP_DIR, doc_path], 
                      stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=120)
        pdf_path = os.path.join(TEMP_DIR, os.path.splitext(os.path.basename(doc_path))[0] + ".pdf")
        return pdf_path if os.path.exists(pdf_path) else None
    except: return None

def encode_image(image_bytes):
    return base64.b64encode(image_bytes).decode('utf-8')

def clean_deepseek_json(response_text):
    clean_text = re.sub(r'<think>.*?</think>', '', response_text, flags=re.DOTALL)
    json_match = re.search(r'\{.*\}', clean_text, flags=re.DOTALL)
    return json_match.group(0) if json_match else "{}"

def get_page_text_with_ocr(page):
    text = page.get_text()
    if len(text.strip()) > 50: return text
    try:
        pix = page.get_pixmap(dpi=150)
        return pytesseract.image_to_string(Image.open(BytesIO(pix.tobytes())))
    except: return ""

def check_text_rescue(context_text):
    keywords = r"(H&E|hematoxylin|eosin|stain|magnification|×\d|x\d|micrograph|histology|biopsy|cytoplasm|nuclei)"
    return bool(re.search(keywords, context_text, re.IGNORECASE))

def is_garbage_page(text):
    if not text or len(text.strip()) < 50: return True
    header = text[:500].lower()
    if any(x in header for x in ["index", "contents", "acknowledgments", "preface", "contributors", "bibliography"]): return True
    return (sum(c.isdigit() for c in text) / len(text)) > 0.15

def is_valid_image(image_bytes):
    try:
        nparr = np.frombuffer(image_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if img is None: return False, "Corrupt"
        h, w = img.shape[:2]
        if w < 100 or h < 100: return False, "Too Small"
        if w/h > 5.0 or w/h < 0.2: return False, "Bad Aspect"
        mean, std = cv2.meanStdDev(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
        if std[0][0] < 15: return False, "Solid Color"
        if mean[0][0] > 245 or mean[0][0] < 10: return False, "Empty/Black"
        return True, ""
    except: return False, "Error"

def smart_crop_collage(image_bytes):
    nparr = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 240, 255, cv2.THRESH_BINARY_INV)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    crops = []
    h, w = img.shape[:2]
    valid_boxes = [cv2.boundingRect(c) for c in contours if cv2.contourArea(c) > (h*w*0.05)]
    valid_boxes.sort(key=lambda b: (b[1] // 50, b[0]))
    for x, y, w, h in valid_boxes:
        _, buf = cv2.imencode('.jpg', img[y:y+h, x:x+w])
        crops.append(buf.tobytes())
    return crops

# --- 2. AI INTERACTION ---

def ask_vision_analyze(image_base64):
    """MiniCPM-V 2.6 on 8GB Node"""
    prompt = """
    Analyze this medical image.
    1. Is this Microscopic Histology? Answer YES or NO.
    2. Is this a Collage? Answer YES or NO.
    3. Describe the visual features in bullet points. Include:
       - Stain type (e.g. H&E)
       - Tissue architecture
       - Cell shapes and features
       - Visible pathologies
    
    Format output exactly like this:
    HISTOLOGY: [YES/NO]
    COLLAGE: [YES/NO]
    DESC: [Your bullet points here]
    """
    
    payload = {
        "model": MODEL_VISION, "prompt": prompt, "images": [image_base64], 
        "stream": False, "keep_alive": -1,
        "options": {"num_predict": 300, "temperature": 0.1}
    }
    
    try:
        resp = requests.post(OLLAMA_URL_VISION, json=payload).json()['response']
        if "Here is" in resp: resp = resp.split("Here is")[0]
        if len(resp) < 50 and "YES" in resp.upper():
             return resp + "\nDESC: Microscopic pathology image."
        return resp
    except Exception as e:
        print(f"    ❌ Vision Error: {e}")
        return "HISTOLOGY: NO\nCOLLAGE: NO\nDESC: Error"

def ask_deepseek_collage_aware(page_text, visual_desc, is_collage):
    """DeepSeek-R1-14B on 16GB Node (Updated to fix '...' output)"""
    instr = "This is a COLLAGE. Look for labels like (A), (B), Left, Right." if is_collage else ""
    
    # NEW PROMPT: Stronger instructions + Fallback handling
    prompt = f"""
    Task: You are a Medical Data Extractor.
    
    Input Data:
    1. Image Description: "{visual_desc}"
    2. Page Text: "{page_text[:5000]}"
    3. Context: {instr}
    
    Instructions:
    1. SEARCH the Page Text for a Figure Caption that matches the Image Description.
    2. EXTRACT the 'Diagnosis' (Pathology name), 'Microscopic Features' (Descriptions), and 'Stain'.
    3. IF THIS IS A QUIZ/QUESTION (e.g., "What is the diagnosis?"):
       - Set "diagnosis" to "Unknown (Quiz Question)".
       - Extract features described in the question stem.
    4. IF NO MATCH FOUND:
       - Set "diagnosis" to "Unknown".
       - DO NOT use "..." or placeholders. Leave fields empty if data is missing.
    
    Output JSON ONLY:
    {{
      "diagnosis": "String",
      "microscopic_features": ["List", "of", "Strings"],
      "stain": "String",
      "raw_caption": "String",
      "sub_parts": {{ "A": "Diagnosis...", "B": "Diagnosis..." }}
    }}
    """
    
    payload = {
        "model": MODEL_LOGIC, 
        "prompt": prompt, 
        "format": "json", 
        "stream": False, 
        "keep_alive": -1,
        "options": {
            "num_ctx": 8192, 
            "num_predict": 1024, 
            "temperature": 0.0  # Zero temp = strict logic
        }
    }
    
    try:
        raw = requests.post(OLLAMA_URL_LOGIC, json=payload).json()['response']
        return json.loads(clean_deepseek_json(raw))
    except Exception as e:
        print(f"    ⚠️ Logic Error: {e}")
        return {"diagnosis": "Error Parsing JSON"}

def ask_deepseek_child_caption(page_text, child_visual_desc, part_label):
    prompt = f"""
    Task: Extract diagnosis for Sub-Image {part_label}.
    
    Input:
    - Visual: "{child_visual_desc}"
    - Text: "{page_text[:4000]}"
    
    Instructions:
    - Find the specific label ({part_label}) in the text.
    - Extract the specific diagnosis for this part.
    - If not found, write "Unknown". Do NOT use "...".
    
    Output JSON ONLY:
    {{
      "diagnosis": "String",
      "microscopic_features": ["List"],
      "specific_caption": "String"
    }}
    """
    
    payload = {
        "model": MODEL_LOGIC, "prompt": prompt, "format": "json", 
        "stream": False, "keep_alive": -1,
        "options": {"num_ctx": 8192, "num_predict": 1024, "temperature": 0.0}
    }
    try:
        raw = requests.post(OLLAMA_URL_LOGIC, json=payload).json()['response']
        return json.loads(clean_deepseek_json(raw))
    except: return {"diagnosis": "Unknown"}

# --- 3. MAIN LOGIC ---
def handle_image(image_bytes, context_text, raw_filename, page_num, img_idx):
    book_name = os.path.splitext(raw_filename)[0]
    img_filename = f"{book_name}_p{page_num}_{img_idx}.jpg"
    
    if os.path.exists(os.path.join(OUTPUT_DIR, "images", img_filename)): 
        print(f"  ⏭️  Skipping (Exists): {img_filename}"); return
    if is_garbage_page(context_text): 
        print(f"  ⏭️  Skipping (Index): {img_filename}"); return
    
    is_valid, r = is_valid_image(image_bytes)
    if not is_valid: 
        print(f"  🗑️  Dropped ({r}): {img_filename}"); return

    b64_img = encode_image(image_bytes)
    llava_res = ask_vision_analyze(b64_img)
    
    vision_says_histology = "HISTOLOGY: YES" in llava_res.upper()
    try: desc = llava_res.split("DESC:")[1].strip()
    except: desc = llava_res
    
    text_says_histology = False
    if not vision_says_histology and check_text_rescue(context_text[:500]):
        text_says_histology = True
        print(f"  ⚠️ Text Rescue! ({img_filename})")

    is_collage = "COLLAGE: YES" in llava_res.upper() or ("(A)" in context_text[:500] and "(B)" in context_text[:500])
    metadata = ask_deepseek_collage_aware(context_text, desc, is_collage)

    if not (vision_says_histology or text_says_histology):
        print(f"  ❌ Rejected: {img_filename}")
        with open(REJECTED_DB, "a") as f: f.write(json.dumps({"file": img_filename, "reason_raw": desc}) + "\n")
        with open(os.path.join(OUTPUT_DIR, "rejected", img_filename), "wb") as f: f.write(image_bytes)
        return

    print(f"  ✅ Accepted: {img_filename}")
    with open(os.path.join(OUTPUT_DIR, "images", img_filename), "wb") as f: f.write(image_bytes)
    with open(ACCEPTED_DB, "a") as f:
        f.write(json.dumps({
            "file": img_filename, "book": book_name, "page": page_num, 
            "type": "collage_parent" if is_collage else "single_image", 
            "is_collage": is_collage, "llava_desc": desc, 
            "page_context": context_text[:5000], **metadata
        }) + "\n")

    if is_collage:
        print("    ✂️ Auto-Splitting Collage...")
        sub_images = smart_crop_collage(image_bytes)
        if len(sub_images) >= 2:
            for i, sub_bytes in enumerate(sub_images):
                part = chr(65 + i)
                child_name = f"{book_name}_p{page_num}_{img_idx}_part{part}.jpg"
                with open(os.path.join(OUTPUT_DIR, "images", child_name), "wb") as f: f.write(sub_bytes)
                print(f"      -> Saved Part {part}")

def process_file(path):
    try:
        if path.endswith(('.doc', '.docx')): path = convert_doc_to_pdf(path) or path
        if not path.endswith(('.pdf', '.epub')): return
        
        doc = fitz.open(path)
        print(f"📖 Processing: {os.path.basename(path)}")
        for i, page in enumerate(doc):
            text = get_page_text_with_ocr(page)
            for j, img in enumerate(page.get_images(full=True)):
                try:
                    base = doc.extract_image(img[0])
                    if len(base["image"]) > 5000: handle_image(base["image"], text, os.path.basename(path), i+1, j)
                except: pass
        doc.close()
    except Exception as e: print(f"  ❌ Error: {e}")

if __name__ == "__main__":
    files = []
    for ext in ['*.pdf', '*.epub', '*.doc', '*.docx']:
        files.extend(glob.glob(os.path.join(INPUT_FOLDER, '**', ext), recursive=True))
    print(f"📚 Found {len(files)} docs. Starting...")
    for f in files: process_file(f)
