# 🎬 Free AI Studio on Kaggle

[![Kaggle Notebook](https://img.shields.io/badge/Run%20on-Kaggle-blue?style=for-the-badge&logo=kaggle)](https://www.kaggle.com/)
[![stable-diffusion.cpp](https://img.shields.io/badge/Engine-stable--diffusion.cpp-orange?style=for-the-badge)](https://github.com/leejet/stable-diffusion.cpp)
[![License: MIT](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)](LICENSE)

Run AI image generation, image editing, and video generation on Kaggle's free Tesla T4 GPU tier. MiniMax H3 Turbo runs through Wan2GP. Other notebooks use [ComfyUI](https://github.com/Comfy-Org/ComfyUI) for FIBO 2.0 and Qwen-Image-2.1, and [stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp) for the GGUF image/video pipelines.

---

## 🗺️ Project Status & Roadmap

This studio is designed to be a unified, future-proof suite for running generative AI on free cloud platforms.

- **`[x]` MiniMax H3 Turbo INT8 Video + Audio** (New)
  - Generate video with synced 32 kHz stereo audio, including dialogue, sound effects, and music. Start from text, an image, or first and last frames. The `fused` variant also supports reference images and a voice sample.
  - Runs the pruned 20B INT8 ConvRot model across both GPUs on Kaggle **T4 x2** using Wan2GP. The default PDMD variant uses four denoising steps.
  - **Under 3 minutes** for a short clip in maintainer testing after setup and model loading. Generation time varies with resolution, duration, and model settings.
- **`[x]` FIBO 2.0 Image Generation & Editing Studio** (New)
  - Beginner-friendly Gradio studio with text-to-image, image editing/remixing, style presets, session gallery, and ZIP export.
  - FIBO 2.0 Edit Turbo INT8 ConvRot + Qwen3-VL 4B INT8 ConvRot + FLUX.2 VAE, running through native ComfyUI nodes.
  - Maintainer-tested on Kaggle across several requests: generation under **25 seconds**, editing under **12 seconds**. Timings exclude setup/downloads and vary by settings and session; no controlled comparison with other pipelines is claimed.
  - Turbo text-to-image is experimental; Bria recommends [FIBO 2.0 Dev](https://huggingface.co/briaai/Fibo-2.0-dev) for generation.
- **`[x]` LTX-Video 2.3 Video Pipeline** (Current Release)
  - Pre-quantized Q3 weights running under VRAM limits.
  - Native spatial latent upscaling (2.0x) pass.
  - Synced audio track generation.
- **`[x]` Qwen-Image-2.1 Turbo Image Pipeline** (Current Release)
  - State-of-the-art Qwen-Image-2.1 with Viggle Turbo 8-step distillation.
  - High-speed Text-to-Image and Image-to-Image (remixing & variations).
  - INT8 ConvRot DiT (7.26 GB) + Qwen3-VL 8B W4A8 Text Encoder (6.31 GB) + Native RGBA VAE (676 MB).
  - Scratch disk redirect to `/tmp` (bypassing Kaggle 20GB disk limit) and fast Cloudflare tunneling.
- **`[x]` Z-Image-Turbo Image Pipeline** (Current Release)
  - Ultra-fast image generation utilizing GGUF models.
  - High-speed inference (under 2 seconds per image) using persistent server RAM configurations.
  - Custom resolution presets and LoRA support.
- **`[x]` Lightning.ai High-Quality Studio (Experimental)** (Current Release)
  - Run video generation directly via CLI execution (`sd-cli`) under the hood to bypass server overhead.
  - Optimized GGUF model paths (`LTX-Video-2.3-FP8`) with Q8 diffusion.
  - One-click launch command via `run_lightning.py`.
- **`[ ]` More Models & Features Coming Soon!**
  - New generative features and community-requested presets will be added as they arrive.

---

## 📂 Repository Structure

To support clean execution, the repository separates user-facing entry points from the core logic:

```
free-aistudio/
├── notebooks/
│   ├── minimax-h3-turbo-int8-video-audio.ipynb  # 🎬 MiniMax H3 Turbo Video + Audio (Kaggle T4 x2)
│   ├── fibo2.ipynb              # 🎨 FIBO 2.0 Image Generation & Editing Studio (Kaggle)
│   ├── qwen-image-2-1.ipynb     # ⚡ Qwen-Image-2.1 Turbo Notebook (Kaggle T2I & I2I Studio)
│   ├── ltx2-3-video.ipynb       # 🎬 LTX-Video 2.3 Jupyter Notebook (Kaggle Video Studio)
│   ├── z-image-turbo.ipynb      # 🖼️ Z-Image-Turbo Jupyter Notebook (Kaggle Image Studio)
│   └── lightning-video.ipynb    # 🎬 LTX-Video 2.3 FP8 Notebook (Lightning.ai Studio)
├── src/                         # 🛠️ Backend helper modules
│   ├── downloader.py            # High-speed model/binary downloader
│   ├── server.py                # Wrapper to launch the C++ inference server
│   └── ui.py                    # Gradio frontend interface
├── run_lightning.py             # ⚡ One-click Python startup CLI for Lightning.ai
└── requirements.txt             # 🐍 Python dependencies
```

---

## ⚡ Quick Start: How to Run on Kaggle

Rather than creating code from scratch, you import one of our pre-configured notebooks directly.

### Step 1: Download your preferred notebook
Save one of the user-facing notebooks from this repository to your local machine:
- 🎬 **[MiniMax H3 Turbo INT8](notebooks/minimax-h3-turbo-int8-video-audio.ipynb)** (Kaggle T4 x2 video generation with synced audio)
- 🎨 **[fibo2.ipynb](notebooks/fibo2.ipynb)** (For FIBO 2.0 image generation, editing/remixing, and session downloads)
- ⚡ **[qwen-image-2-1.ipynb](notebooks/qwen-image-2-1.ipynb)** (For ultra-fast Qwen 2.1 Text-to-Image & Image-to-Image remixing)
- 🎬 **[ltx2-3-video.ipynb](notebooks/ltx2-3-video.ipynb)** (For video generation)
- 🖼  **[z-image-turbo.ipynb](notebooks/z-image-turbo.ipynb)** (For image generation)

### Step 2: Upload to Kaggle
1. Go to [Kaggle Notebooks](https://www.kaggle.com/code) and click **New Notebook**.
2. Click **File** → **Upload Notebook** and select the `.ipynb` file you just downloaded.
3. In the notebook settings panel (right-hand sidebar):
   - Set **Accelerator** to **GPU T4**. Select **GPU T4 x2** for MiniMax H3 Turbo, which requires both GPUs.
   - Ensure **Internet** is turned **On**.

### Step 3: Run the Cells
Once imported, run the pre-made cells in sequence:
- **For MiniMax H3 Turbo**: Run Step 1 to install dependencies and download roughly 40 GB of weights, then run Step 2 to load the model and launch the studio. Open the Cloudflare or Gradio link printed by Step 2. Try **480p, 5 seconds, and 4 steps** with the default `pdmd` variant. To use reference images or a voice sample, select `H3_VARIANT = "fused"` in Step 1. Finished MP4s with audio are saved to `/kaggle/working/outputs`.
- **For FIBO 2.0**: Run Steps 1–4 in order in a fresh GPU session. The notebook installs ComfyUI, downloads roughly 14 GB of weights into temporary `/tmp` storage, and launches the Gradio studio through a public Cloudflare link. Start with 4 steps. Use **Text to Image** to generate, **Image Edit & Remix** to upload and edit, and **Session History & Download** to export original PNGs as a ZIP before ending the session. Anyone with the tunnel link can access the running studio. Troubleshooting and credits are included in the notebook.
- **For Qwen-Image-2.1 Turbo**: Run the cells from Step 1 through Step 5. The notebook will automatically redirect Hugging Face / Torch cache to `/tmp` (bypassing Kaggle's 20 GB disk limit), download all INT8 DiT and Qwen3-VL 8B weights via fast multi-threaded `aria2c` (~90s), boot the ComfyUI backend daemon, and print your public Cloudflare Tunnel link (`*.trycloudflare.com`) to launch the interactive Gradio UI.
- **For LTX-Video & Z-Image-Turbo**: The notebook will automatically sync the repository code, download the pre-built C++ server binary and optimized model weights, launch the background API inference server, and display your Gradio Web UI link.

## ⚡ Quick Start: How to Run on Lightning.ai (Experimental)

To run the experimental high-quality FP8 model studio, you need a CUDA-enabled environment.

### Step 1: Create a Studio and Attach a GPU
1. Go to [Lightning.ai](https://lightning.ai/) and log in (or create a free account).
2. Click **Create Studio** in your dashboard.
3. Switch the hardware to an **L4 GPU** (or any CUDA-enabled GPU).
   > [!IMPORTANT]
   > Do **NOT** run this in a CPU-only environment, or the engine will fail to initialize.

### Step 2: Clone the Repository inside the Studio
1. Open a **Terminal** window in the Studio (you can find it in the bottom panel or by selecting "New Terminal").
2. Copy and run the following command to clone this repository into your workspace:
   ```bash
   git clone https://github.com/airesearch-official/free-aistudio.git
   ```
3. Navigate into the cloned folder:
   ```bash
   cd free-aistudio
   ```

### Step 3: Run the Studio
1. Run the script:
   ```bash
   python run_lightning.py
   ```
2. The script will download the prebuilt binary, download the models persistently, and launch the Gradio Web UI with a public `*.gradio.live` link.
3. The UI will execute video generation tasks on-demand via the `sd-cli` binary.

---

## 💡 Key Configurations & Optimizations

- **Viggle Turbo 8-Step Distillation**: Qwen-Image-2.1 leverages Viggle Turbo 8-step sampling (`res_multistep` + `AuraFlow` shift 3.0) with an INT8 ConvRot DiT and W4A8 Qwen3-VL text encoder for photorealistic generation in under 10 seconds on a free Kaggle T4 GPU.
- **Scratch Disk `/tmp` Redirect**: Bypasses Kaggle's 20 GB root storage limit by dynamically routing Hugging Face, Torch, and ComfyUI cache paths into `/tmp`.
- **VRAM Saving (VAE Tiling)**: Video VAE decoding is split into tiles (`--vae-tiling`) to prevent Kaggle's T4 GPU from running Out-of-Memory (OOM) during video generation.
- **FIBO 2.0 INT8 ConvRot**: Uses quantized safetensors with ComfyUI `--lowvram`, a 4-step default, reference-image conditioning for editing, and lightweight WebP previews while retaining original PNGs for download.
- **Model Quantization (C++ pipelines)**: Uses highly-quantized GGUF formats (e.g. Q3/Q4) to fit multiple large model weights simultaneously in memory.
- **Persistent Server Loading**: Starting the server once in the background eliminates reload delays. Subsequent requests generate images/videos instantly.

---

## ❤️ Credits
Built by the YouTube community for free AI generation. Inference powered by [ComfyUI](https://github.com/Comfy-Org/ComfyUI) and [stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp).

The MiniMax H3 Turbo notebook was created by **AIQUEST Academy** and uses Wan2GP for inference.

The FIBO notebook credits [BRIA AI](https://huggingface.co/briaai/Fibo-2.0-edit-turbo) for FIBO 2.0, [Comfy Org](https://huggingface.co/Comfy-Org/Fibo-2.0) for the repackaged INT8 ConvRot weights, Qwen for the text encoder, and Black Forest Labs for the FLUX.2 VAE. The interface and downloads use Gradio, Cloudflare Tunnel, and aria2.

**FIBO model terms:** the upstream model cards list **CC BY-NC 4.0** for the weights and require a separate BRIA agreement for commercial use. See the [original model card](https://huggingface.co/briaai/Fibo-2.0-edit-turbo) and [Comfy Org model card](https://huggingface.co/Comfy-Org/Fibo-2.0) for terms and attribution. Downloaded weights and dependencies retain their own licenses.
