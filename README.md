# 🍞 OpenVINO LoRA Baker (Combiner & Converter)

A lightweight Python GUI tool to permanently fuse multiple **LoRAs** (`.safetensors`) into a **Stable Diffusion (SD 1.5)** or **SDXL** (such as Pony Diffusion & Illustrious XL) base model, and convert the result directly into a compressed **OpenVINO (INT8 / INT4)** model.

Ideal for CPU-based AI image generators like **FastSDCPU**, where external LoRAs cannot be loaded on top of OpenVINO models during inference.

---

## ✨ Features
* **Supports all input formats:** Load base models directly via a Hugging Face Repository ID, an extracted local Diffusers folder, or a single `.safetensors` / `.ckpt` checkpoint file.
* **Multi-LoRA Fusing:** Add multiple style, character, or speed-up LoRAs (such as *SDXL-Lightning 4-step / 8-step*) at once with custom weights.
* **OpenVINO Compression (INT8 & INT4):** Shrinks heavy 6–14 GB checkpoints down to ~3.5–4.5 GB so they run smoothly on consumer hardware without out-of-memory crashes.
* **Safe Low-RAM Mode:** Uses memory-efficient loading (`low_cpu_mem_usage`) without triggering *meta-tensor* errors when saving.
* **Automatic Cleanup:** Automatically deletes heavy temporary intermediate folders once the conversion is complete.

---

## 📋 Requirements
You only need **Python 3.10+** and a few standard libraries (if you already have **FastSDCPU** installed, all dependencies are already included in its `env` folder!):

```bash
pip install torch diffusers transformers accelerate optimum[openvino] safetensors
```

---

## 🚀 Usage

1. **Launch the application:**
   ```bash
   python lorabaker.py
   ```
   *(If you are using FastSDCPU's Python environment on Windows, run:*
   `C:\path\to\fastsdcpu-main\env\Scripts\python.exe lorabaker.py`)*

2. **Select your Base Model:** Enter a Hugging Face ID (e.g. `stabilityai/sdxl-turbo`), browse to a local model folder, or click **Blader .safetensors...** to select a single checkpoint file (e.g. Pony XL or Illustrious XL).
3. **Add LoRAs:** Click **+ LoRA Toevoegen** and pick one or more `.safetensors` LoRA files along with their desired weight (e.g. `0.8`).
4. **Choose Output Directory:** Select an empty folder on a drive with enough free space (at least 20–30 GB free during conversion).
5. **Select Compression & Start:**
   * Choose **INT8** for the best image quality on SDXL / Pony / Illustrious.
   * Choose **INT4** for maximum disk and RAM savings.
   * Click **Start Combineren & Converteren**.

---

## 💡 Recommended Settings for FastSDCPU
If you baked an **8-step SDXL-Lightning LoRA** into your SDXL/Pony/Illustrious checkpoint:
* **Use OpenVINO:** Enabled (point to your new output folder)
* **Tiny Decoder (TAESD):** Enabled (saves ~2 GB of RAM)
* **Use LCM-LoRA:** Disabled (the speed-up LoRA is already baked in!)
* **Steps:** `6` to `8`
* **Guidance Scale (CFG):** `1.5` to `2.0`
