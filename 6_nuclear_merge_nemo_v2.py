import os
os.environ["CUDA_VISIBLE_DEVICES"] = "1"

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

# --- PATHS ---
base_model_id = "mistralai/Mistral-Nemo-Instruct-2407"
# Assuming you run the script from the project's root folder
adapter_path = "./mistral_nemo_resident_v2_final" 
output_dir = "./mistral_nemo_full_v2"

print(f"⏳ Loading Base Model (Mistral-Nemo 12B)... This will take a moment.")
# We use bfloat16 because that is Nemo's native datatype.
# We FORCE device_map="cpu" to use your 32GB system RAM. Merging on the 16GB eGPU will crash.
base_model = AutoModelForCausalLM.from_pretrained(
    base_model_id,
    torch_dtype=torch.bfloat16,
    device_map="cpu", 
)

print("⏳ Loading Tekken Tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(base_model_id)

print(f"⏳ Loading your Custom Adapter from: {adapter_path}")
# This snaps your trained layers onto the base model
model = PeftModel.from_pretrained(base_model, adapter_path)

print("🔗 Merging Adapter into Base Model (Permanent)...")
print("   (This might take 2-5 minutes on CPU. Grab a coffee!)")
model = model.merge_and_unload()

print(f"💾 Saving Full Model to: {output_dir}")
model.save_pretrained(output_dir)
tokenizer.save_pretrained(output_dir)

print("✅ SUCCESS. The folder is ready for GGUF conversion.")
