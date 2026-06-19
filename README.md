# Portfolio AI Chatbot

A fine-tuned conversational assistant for **Vipra Sharma's portfolio**. Built with LoRA on [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) and served through a polished Streamlit chat interface.

Ask about skills, experience, projects, education, and career goals — the assistant responds using knowledge from a curated Q&A dataset.

---

## Features

- **Portfolio-focused chatbot** — answers questions about Vipra Sharma's background
- **Multi-turn conversation** — remembers context within a session
- **LoRA fine-tuning** — lightweight adapter on Qwen2.5-0.5B-Instruct
- **Modern Streamlit UI** — chat bubbles, suggested prompts, sidebar, and responsive layout
- **Cached model loading** — model loads once per session for faster replies

---

## Demo

Run locally and open the app in your browser:

```bash
streamlit run app.py
```

Suggested starter questions:

- Who is Vipra Sharma?
- What are your strongest technical skills?
- Tell me about your projects.
- What is your professional background?

---

## Project structure

```
.
├── app.py                 # Streamlit portfolio chatbot
├── data1.json             # Fine-tuning Q&A dataset
├── checkpoint-68/         # LoRA adapter weights (PEFT)
├── training/
│   └── train_lora_colab.py  # Colab training script reference
├── requirements.txt
├── .streamlit/
│   └── config.toml        # Streamlit theme
└── README.md
```

---

## Quick start

### 1. Clone the repository

```bash
git clone https://github.com/VipraSharma270/portfolio-ai-chatbot.git
cd portfolio-ai-chatbot
```

### 2. Create a virtual environment (recommended)

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the chatbot

```bash
streamlit run app.py
```

The first launch downloads the base model from Hugging Face (~1 GB) and loads the LoRA adapter. This can take a few minutes on first run.

---

## Tech stack

| Layer | Technology |
|-------|------------|
| Base model | Qwen2.5-0.5B-Instruct |
| Fine-tuning | LoRA (PEFT) via Unsloth |
| Inference | Transformers + PEFT |
| Frontend | Streamlit |
| Runtime | PyTorch |

---

## Training

The model was fine-tuned on `data1.json`, a JSONL-style dataset of portfolio Q&A pairs in chat message format.

Training was done in Google Colab using Unsloth. See `training/train_lora_colab.py` for the reference script.

To retrain:

1. Upload `data1.json` to Colab
2. Run the training script with a GPU runtime
3. Replace `checkpoint-68/` with the new adapter output

---

## Requirements

- Python 3.10+
- ~4 GB RAM (CPU inference supported)
- Internet connection for first-time model download

---

## Author

**Vipra Sharma** — AI Engineer

- GitHub: [@VipraSharma270](https://github.com/VipraSharma270)

---

## License

This project is licensed under the [MIT License](LICENSE).
