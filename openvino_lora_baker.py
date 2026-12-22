import os
import gc
import shutil
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, simpledialog

import torch
from diffusers import DiffusionPipeline, StableDiffusionXLPipeline, StableDiffusionPipeline
from optimum.exporters.openvino import main_export

class OpenVINOLoraBakerApp:
    def __init__(self, root):
        self.root = root
        self.root.title("OpenVINO LoRA Combiner & Converter (SD / SDXL / FLUX)")
        self.root.geometry("680x560")
        self.root.resizable(False, False)

        self.loras = []  # List of tuples: (path, weight)

        # --- 1. Base Model ---
        tk.Label(
            root,
            text="1. Basismodel (Hugging Face ID, lokale map of .safetensors bestand):",
            font=("Segoe UI", 9, "bold"),
        ).pack(anchor="w", padx=15, pady=(12, 2))

        frame_base = tk.Frame(root)
        frame_base.pack(fill="x", padx=15)

        self.base_model_var = tk.StringVar(value="stabilityai/sdxl-turbo")
        tk.Entry(frame_base, textvariable=self.base_model_var, width=48).pack(
            side="left", padx=(0, 5)
        )
        tk.Button(frame_base, text="Blader Map...", command=self.browse_base_model).pack(
            side="left", padx=(0, 4)
        )
        tk.Button(frame_base, text="Blader .safetensors...", command=self.browse_base_file).pack(
            side="left"
        )

        # --- 2. Multiple LoRAs ---
        tk.Label(
            root,
            text="2. Geselecteerde LoRA's (.safetensors):",
            font=("Segoe UI", 9, "bold"),
        ).pack(anchor="w", padx=15, pady=(12, 2))

        frame_lora = tk.Frame(root)
        frame_lora.pack(fill="x", padx=15)

        self.lora_listbox = tk.Listbox(frame_lora, height=6, width=70)
        self.lora_listbox.pack(side="left", padx=(0, 5))

        frame_lora_btns = tk.Frame(frame_lora)
        frame_lora_btns.pack(side="left", fill="y")
        tk.Button(
            frame_lora_btns, text="+ LoRA Toevoegen", width=16, command=self.add_lora
        ).pack(pady=2)
        tk.Button(
            frame_lora_btns,
            text="Gewicht Wijzigen",
            width=16,
            command=self.edit_lora_weight,
        ).pack(pady=2)
        tk.Button(
            frame_lora_btns, text="- Verwijderen", width=16, command=self.remove_lora
        ).pack(pady=2)

        # --- 3. Output Directory ---
        tk.Label(
            root,
            text="3. Uitvoermap voor OpenVINO model:",
            font=("Segoe UI", 9, "bold"),
        ).pack(anchor="w", padx=15, pady=(12, 2))

        frame_out = tk.Frame(root)
        frame_out.pack(fill="x", padx=15)

        self.output_dir_var = tk.StringVar()
        tk.Entry(frame_out, textvariable=self.output_dir_var, width=64).pack(
            side="left", padx=(0, 5)
        )
        tk.Button(frame_out, text="Blader Map...", command=self.browse_output_dir).pack(
            side="left"
        )

        # --- 4. Options (Compression & Low-RAM) ---
        frame_opts = tk.Frame(root)
        frame_opts.pack(fill="x", padx=15, pady=(10, 0))

        tk.Label(frame_opts, text="Compressie:", font=("Segoe UI", 9, "bold")).pack(
            side="left"
        )
        self.weight_format_var = tk.StringVar(value="int8")
        tk.Radiobutton(
            frame_opts, text="INT8 (Standaard / SDXL)", variable=self.weight_format_var, value="int8"
        ).pack(side="left", padx=8)
        tk.Radiobutton(
            frame_opts, text="INT4 (Kleiner / FLUX)", variable=self.weight_format_var, value="int4"
        ).pack(side="left", padx=8)

        self.low_ram_var = tk.BooleanVar(value=True)
        tk.Checkbutton(
            frame_opts,
            text="Low-RAM modus (veilig)",
            variable=self.low_ram_var,
            font=("Segoe UI", 9, "bold"),
            fg="#005A9E",
        ).pack(side="right")

        # --- 5. Start & Log ---
        self.start_btn = tk.Button(
            root,
            text="Start Combineren & Converteren",
            bg="#0078D7",
            fg="white",
            font=("Segoe UI", 10, "bold"),
            command=self.start_process,
        )
        self.start_btn.pack(pady=14, ipadx=12, ipady=4)

        self.log_text = tk.Text(
            root,
            height=10,
            width=80,
            state="disabled",
            bg="#1e1e1e",
            fg="#d4d4d4",
            font=("Consolas", 8),
        )
        self.log_text.pack(padx=15, pady=(0, 10))

    def log(self, message):
        self.root.after(0, self._append_log, message)

    def _append_log(self, message):
        self.log_text.config(state="normal")
        self.log_text.insert(tk.END, message + "\n")
        self.log_text.see(tk.END)
        self.log_text.config(state="disabled")
    def browse_base_model(self):
        folder = filedialog.askdirectory(title="Selecteer lokale basismodel-map")
        if folder:
            self.base_model_var.set(folder)

    def browse_base_file(self):
        file_path = filedialog.askopenfilename(
            title="Selecteer los basismodel (.safetensors / .ckpt)",
            filetypes=[("Model bestanden", "*.safetensors *.ckpt"), ("Alle bestanden", "*.*")],
        )
        if file_path:
            self.base_model_var.set(file_path)

    def browse_output_dir(self):
        folder = filedialog.askdirectory(title="Selecteer uitvoermap voor OpenVINO model")
        if folder:
            self.output_dir_var.set(folder)

    def add_lora(self):
        files = filedialog.askopenfilenames(
            title="Kies een of meerdere LoRA bestanden",
            filetypes=[("Safetensors", "*.safetensors"), ("Alle bestanden", "*.*")],
        )
        for f in files:
            weight = simpledialog.askfloat(
                "LoRA Gewicht",
                f"Geef gewicht voor:\n{os.path.basename(f)}\n(bijv. 0.8)",
                initialvalue=0.8,
                minvalue=-2.0,
                maxvalue=2.0,
            )
            if weight is not None:
                self.loras.append((f, weight))
                self.refresh_lora_list()

    def edit_lora_weight(self):
        sel = self.lora_listbox.curselection()
        if not sel:
            return
        idx = sel[0]
        path, old_w = self.loras[idx]
        new_w = simpledialog.askfloat(
            "Gewicht aanpassen",
            f"Nieuw gewicht voor {os.path.basename(path)}:",
            initialvalue=old_w,
        )
        if new_w is not None:
            self.loras[idx] = (path, new_w)
            self.refresh_lora_list()

    def remove_lora(self):
        sel = self.lora_listbox.curselection()
        if not sel:
            return
        del self.loras[sel[0]]
        self.refresh_lora_list()

    def refresh_lora_list(self):
        self.lora_listbox.delete(0, tk.END)
        for path, weight in self.loras:
            self.lora_listbox.insert(
                tk.END, f"[{weight:.2f}]  {os.path.basename(path)}"
            )

    def start_process(self):
        base_model = self.base_model_var.get().strip()
        output_dir = self.output_dir_var.get().strip()

        if not base_model or not output_dir:
            messagebox.showwarning(
                "Ontbrekende gegevens", "Vul een basismodel en een uitvoermap in."
            )
            return

        self.start_btn.config(state="disabled")
        threading.Thread(
            target=self.run_conversion, args=(base_model, output_dir), daemon=True
        ).start()

    def run_conversion(self, base_model, output_dir):
        temp_dir = os.path.join(output_dir, "_temp_fused_hf")
        low_ram = self.low_ram_var.get()
        is_flux = "flux" in base_model.lower()
        is_single_file = os.path.isfile(base_model) and base_model.lower().endswith((".safetensors", ".ckpt"))

        try:
            dtype = torch.bfloat16 if is_flux else torch.float16
            self.log(f"1. Basismodel laden: {os.path.basename(base_model)} (dtype: {dtype})...")

            load_kwargs = {
                "torch_dtype": dtype,
                "low_cpu_mem_usage": True,
            }
            if low_ram:
                self.log("   -> Low-RAM modus actief: zuinig geheugenbeheer zonder meta-tensor blokkade.")

            if is_single_file:
                self.log("   -> Los .safetensors bestand gedetecteerd...")
                try:
                    pipe = StableDiffusionXLPipeline.from_single_file(base_model, **load_kwargs)
                except Exception:
                    self.log("   -> Geen SDXL-bestand, probeer SD 1.5...")
                    pipe = StableDiffusionPipeline.from_single_file(base_model, **load_kwargs)
            else:
                pipe = DiffusionPipeline.from_pretrained(base_model, **load_kwargs)
            gc.collect()

            if self.loras:
                adapter_names = []
                adapter_weights = []
                for i, (lora_path, weight) in enumerate(self.loras):
                    adapter_name = f"lora_{i}"
                    self.log(
                        f"2. LoRA laden: {os.path.basename(lora_path)} ({weight})..."
                    )
                    pipe.load_lora_weights(lora_path, adapter_name=adapter_name)
                    adapter_names.append(adapter_name)
                    adapter_weights.append(weight)
                    gc.collect()

                self.log("3. LoRA's combineren en inbakken...")
                pipe.set_adapters(adapter_names, adapter_weights=adapter_weights)
                pipe.fuse_lora(adapter_names=adapter_names, lora_scale=1.0)
                pipe.unload_lora_weights()
                gc.collect()

            self.log("4. Samengevoegd model tijdelijk opslaan...")
            os.makedirs(temp_dir, exist_ok=True)
            
            for name, module in pipe.components.items():
                if isinstance(module, torch.nn.Module):
                    module.to("cpu")

            pipe.save_pretrained(temp_dir, safe_serialization=True)

            self.log("   -> Werkgeheugen vrijmaken voor OpenVINO-export...")
            del pipe
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            fmt = self.weight_format_var.get()
            self.log(f"5. Converteren naar OpenVINO ({fmt.upper()})... Dit kan even duren.")

            main_export(
                model_name_or_path=temp_dir,
                output=output_dir,
                task="text-to-image",
                weight_format=fmt,
                device="cpu",
            )

            self.log("6. Tijdelijke mappen opruimen...")
            shutil.rmtree(temp_dir, ignore_errors=True)
            gc.collect()

            self.log("=== KLAAR! OpenVINO model opgeslagen. ===")
            self.root.after(0, self._show_success)

        except Exception as e:
            err_msg = str(e)
            self.log(f"FOUT: {err_msg}")
            shutil.rmtree(temp_dir, ignore_errors=True)
            self.root.after(0, lambda: self._show_error(err_msg))
        finally:
            self.root.after(0, lambda: self.start_btn.config(state="normal"))

    def _show_success(self):
        messagebox.showinfo("Succes", "Het model is geconverteerd naar OpenVINO!")

    def _show_error(self, msg):
        messagebox.showerror("Fout opgetreden", msg)

if __name__ == "__main__":
    root = tk.Tk()
    app = OpenVINOLoraBakerApp(root)
    root.mainloop()
