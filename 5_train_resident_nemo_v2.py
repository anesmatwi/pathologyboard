import os
# Route to the eGPU
os.environ["CUDA_VISIBLE_DEVICES"] = "1" 

from unsloth import FastLanguageModel
import torch
from trl import SFTTrainer
from transformers import TrainingArguments
from datasets import load_dataset
from transformers.trainer_utils import get_last_checkpoint

# --- CONFIGURATION ---
INPUT_DATA = "biomistral_resident_final_v2.json" 
OUTPUT_DIR = "mistral_nemo_resident_v2_final" # Clean slate directory

# The physical VRAM safety ceiling
MAX_SEQ_LENGTH = 512 
LOAD_IN_4BIT = True 

print("⏳ Loading Mistral-Nemo 12B (4-bit)...")
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name = "unsloth/mistral-nemo-instruct-2407-bnb-4bit",
    max_seq_length = MAX_SEQ_LENGTH,
    dtype = None,
    load_in_4bit = LOAD_IN_4BIT,
)

model = FastLanguageModel.get_peft_model(
    model,
    r = 16, 
    # MAXIMUM INTELLIGENCE: All attention and MLP layers targeted
    target_modules = ["q_proj", "k_proj", "v_proj", "o_proj",
                      "gate_proj", "up_proj", "down_proj"], 
    lora_alpha = 16,
    lora_dropout = 0.05,          # ANTI-OVERFITTING
    bias = "none",
    use_gradient_checkpointing = "unsloth", # VRAM OPTIMIZATION
    random_state = 3407,
)

alpaca_prompt = """Below is an instruction that describes a task, paired with an input that provides further context. Write a response that appropriately completes the request.

### Instruction:
{}

### Input:
{}

### Response:
{}"""

def formatting_prompts_func(examples):
    instructions = examples["instruction"]
    inputs       = examples["input"]
    outputs      = examples["output"]
    texts = []
    for instruction, input, output in zip(instructions, inputs, outputs):
        text = alpaca_prompt.format(instruction, input, output) + tokenizer.eos_token
        texts.append(text)
    return { "text" : texts, }

print(f"📂 Loading dataset: {INPUT_DATA}")
dataset = load_dataset("json", data_files=INPUT_DATA, split="train")
dataset = dataset.map(formatting_prompts_func, batched = True)

# --- THE SURVIVAL FILTER ---
print(f"🛡️ Filtering out the outliers (> {MAX_SEQ_LENGTH} tokens)...")
def filter_long_sequences(example):
    # Check if the tokenized length is safely under our VRAM ceiling
    return len(tokenizer.encode(example["text"])) <= MAX_SEQ_LENGTH

# num_proc=2 uses multiprocessing to speed up the filtering
dataset = dataset.filter(filter_long_sequences, num_proc=2) 
print(f"✅ Filter complete. Safe training pairs remaining: {len(dataset)}")

print("🚀 Starting Training (Nemo 12B V2)...")
trainer = SFTTrainer(
    model = model,
    tokenizer = tokenizer,
    train_dataset = dataset,
    dataset_text_field = "text",
    max_seq_length = MAX_SEQ_LENGTH,
    dataset_num_proc = 2,
    packing = False, 
    args = TrainingArguments(
        per_device_train_batch_size = 1, 
        gradient_accumulation_steps = 8, 
        warmup_steps = 10,
        num_train_epochs = 2,         # ANTI-OVERFITTING
        learning_rate = 2e-4,
        fp16 = not torch.cuda.is_bf16_supported(),
        bf16 = torch.cuda.is_bf16_supported(),
        logging_steps = 1,
        optim = "adamw_8bit",
        weight_decay = 0.05,          # ANTI-OVERFITTING
        lr_scheduler_type = "cosine", # ANTI-OVERFITTING
        seed = 3407,
        output_dir = OUTPUT_DIR,
        report_to = "none",
    ),
)

# --- RESUME LOGIC (Kept intact just in case you ever pause and restart) ---
last_checkpoint = get_last_checkpoint(OUTPUT_DIR)
if last_checkpoint:
    print(f"🔄 Resuming from checkpoint: {last_checkpoint}")
    trainer.train(resume_from_checkpoint=True)
else:
    print("▶️ Starting fresh training run...")
    trainer.train()

print(f"💾 Saving to {OUTPUT_DIR}...")
model.save_pretrained(OUTPUT_DIR) 
tokenizer.save_pretrained(OUTPUT_DIR)

print("✅ DONE! The V2 Nemo Resident is trained.")
