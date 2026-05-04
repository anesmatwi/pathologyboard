



# 🔬 Local AI Pathology Pipeline (Tumor Board Simulator)


An autonomous, multi-agent AI pipeline for processing H&E stained histology slides, generating structured pathological data, and simulating a pairwise diagnostic cross-examination (Tumor Board).

This project operates entirely locally, ensuring 100% patient data privacy.
## 🧠 System Architecture


The pipeline is designed for a distributed, dual-node local Kubernetes/Docker environment to maximize GPU VRAM efficiency. It splits tasks between a "Worker" node for rapid visual triage and a high-memory "Brain" node for deep reasoning.
- **Worker Node (Vision & Triage) - e.g., RTX 4060 (8GB VRAM):**
  * **The Student:** Runs `MiniCPM-V` to perform initial, objective visual scans of histology slides.
  * **The Triage:** Runs `DeepSeek-R1 (8B)` to generate an initial differential diagnosis based on clinical history and visual findings.
- **Brain Node (Reasoning & Debate) - e.g., RTX 5060 Ti (16GB VRAM):**
  * **The Resident:** Runs a custom fine-tuned `Mistral-Nemo (12B)` adapter to translate raw visual descriptions into structured JSON tags and argue for specific diagnoses.
  * **The Attending:** Runs `DeepSeek-R1 (14B)` to judge the residents' cross-examination and synthesize the final pathology report.

## ⚙️ The Agentic Workflow

1. **Visual Scan:** The vision model extracts raw morphology (Architecture, Cells, Nuclei, Stroma) from the image.
2. **Tag Extraction:** The fine-tuned LLM normalizes the raw text into structured JSON.
3. **Informed Triage:** The fast reasoning model generates a top-3 differential diagnosis.
4. **Pairwise Debate:** The system loops through the differential. The "Resident" model must actively defend one diagnosis against another, proving why the visual evidence supports it.
5. **Final Report:** The "Attending" 14B model reviews the debate transcript, filters out hallucinations using an "escape hatch" prompt, and outputs a formatted clinical report.

## 🚀 Installation & Setup


**1. Clone the repository:**

```bash
git clone https://github.com/anesmatwi/pathologyboard.git
cd pathologyboard
```

**2. Configure Environment Variables:**
Copy the example configuration file and update it with your local node IPs and directories.

```bash
cp .env.example .env
```

**3. Install Python Dependencies:**

```bash
pip install -r requirements.txt
```

**4. Build the Custom Resident Model (Ollama):**
Once you have quantized your fine-tuned model into `.gguf` format using `llama.cpp`, you need to load it into your Brain node's Ollama instance. Use the provided `Modelfile` to ensure the context window (8192) and stop tokens are configured correctly.

```bash
ollama create nemo-resident-v2 -f Modelfile
```

**5. Run the Pipeline:**

```bash
python 8_hospital_inference.py path/to/slide.jpg --history "65yo male, smoker" --location "Lung"
```
## ⚠️ Disclaimer


This project is an experimental tool built for educational and resume-portfolio purposes. It is **not** a certified medical device. Do not use this software for clinical decision-making or actual patient diagnosis.