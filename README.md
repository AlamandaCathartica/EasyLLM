# EasyLLM

[![Open in Colab](assets/colab-badge.svg)](https://colab.research.google.com/github/AlamandaCathartica/EasyLLM/blob/main/GUI_LLM.ipynb)

A simple chat interface for running **LLMs up to 13B** on a small GPU. It runs in Google Colab (the free T4 works) or on your own machine, and keeps everything in one page: pick a model, load it in 4-bit, chat, and watch what the engine is doing.

![EasyLLM chat](assets/gui-chat.png)

## What it does

**Load**
- Ready-made presets from 3B to 13B, or paste any Hugging Face link (for example `https://huggingface.co/allenai/SERA-8B`).
- fp16, 8-bit or 4-bit (NF4). A live estimate tells you whether the model fits your GPU before you press Load.
- Gated models work with a Hugging Face token (Colab secret `HF_TOKEN`, or the field in Settings).

![Settings](assets/gui-settings.png)

**Chat**
- **Image input for multimodal models** (for example Qwen3.5 9B). Attach, paste or drag in up to 4 images per message and ask about them. The image button is locked until a multimodal model is loaded, and the server refuses images for text-only models.
- **Thinking switch** (Settings > Generation) for models with a thinking mode such as Qwen3.5. Turn it off for faster, shorter replies. When it is on, the reasoning appears in a collapsible "Thought process" block and is not sent back as chat history. The switch is locked for models that have no thinking mode.
- Wide chat view with streaming replies, Markdown and code blocks, copy, regenerate and stop.
- System prompt, max new tokens, temperature, top-p and repetition penalty in the Settings dialog.
- Tokens and speed shown under each reply. Export or clear the chat any time.

**See everything**
- The **log** button shows all of the engine's output: Python prints and warnings, Hugging Face download progress, bitsandbytes/CUDA messages and the Cloudflare tunnel.

![Log](assets/gui-log.png)

## Multimodal models (images)

Pick **Qwen3.5 9B (vision)** from the presets, or paste any vision-language repo, and press **Load model**. EasyLLM checks the model's config: if it has a vision encoder and its image processor loads, the header shows `· vision` and the image button unlocks. For any other model the button stays locked.

- Images are shrunk to 896 px on the long side (in the browser and again on the server), so each one costs roughly 1000 tokens of context.
- 4-bit keeps the vision encoder in 16-bit (quantizing it hurts quality), so a 9B vision model needs about 2 GiB more than a text-only 9B. It still fits on a free T4 in 4-bit.
- Qwen3.5 needs `transformers>=5.2`. The notebook installs it; locally run `pip install -U -r requirements.txt`.
- Image bytes stay in memory only: after a page reload the chat keeps the text and shows how many images were attached.

## How to use it

1. Open the Colab link at the top and choose a **T4 GPU** runtime.
2. Run the cell and open the private link it prints.
3. Pick a model or paste a link, choose **4-bit** for 7B and larger, and press **Load model**.

You do not need to upload any files. The engine and GUI are downloaded from this repository each time you run the cell, and the link is protected by a private key.

## Run it locally

```
pip install -r requirements.txt     # plus a CUDA build of torch
python gui/easyllm_gui.py
```

Then open `http://127.0.0.1:7860`. To look around without a GPU, run `python gui/easyllm_gui.py --demo`, which simulates a model.

## Repository layout

| Path | What it is |
|---|---|
| `GUI_LLM.ipynb` | The only notebook: clones this repo, installs requirements, starts the GUI and the tunnel |
| `gui/easyllm_gui.py` | The engine and server (loads models, streams chat, collects the log) |
| `gui/web/index.html` | The web page |
| `gui/tunnel.py` | Cloudflare quick tunnel helper |
| `VERSION` | Shown in the notebook output and the server log |
