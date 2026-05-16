# scripts/download_mistral_gguf.py
import argparse
import os
from huggingface_hub import hf_hub_download

QUANT_TO_FILENAME = {
    # alias -> filename di repo TheBloke/Mistral-7B-Instruct-v0.2-GGUF
    "q4":  "mistral-7b-instruct-v0.2.Q4_K_M.gguf",
    "q4_k_m": "mistral-7b-instruct-v0.2.Q4_K_M.gguf",
    "q5":  "mistral-7b-instruct-v0.2.Q5_K_M.gguf",   # good balance (≈4.7–5.0 GB)
    "q5_k_m": "mistral-7b-instruct-v0.2.Q5_K_M.gguf",
    "q6":  "mistral-7b-instruct-v0.2.Q6_K.gguf",     # kualitas lebih tinggi, memori lebih besar
    "q6_k": "mistral-7b-instruct-v0.2.Q6_K.gguf",
    "q8":  "mistral-7b-instruct-v0.2.Q8_0.gguf",     # hampir FP32, sangat besar
    "q8_0": "mistral-7b-instruct-v0.2.Q8_0.gguf",
}

def main():
    ap = argparse.ArgumentParser(description="Download Mistral-7B Instruct (GGUF) for llama.cpp")
    ap.add_argument("--repo", default="TheBloke/Mistral-7B-Instruct-v0.2-GGUF",
                    help="HF repo id sumber GGUF")
    ap.add_argument("--quant", default="q5",
                    help="Pilihan kuantisasi: q4, q5, q6, q8 (alias q4_k_m, q5_k_m, q6_k, q8_0)")
    ap.add_argument("--out", default="models/mistral-7b-instruct-v0.2",
                    help="Folder tujuan penyimpanan file .gguf")
    ap.add_argument("--filename", default=None,
                    help="Override nama file .gguf (jika ingin manual)")
    ap.add_argument("--token", default=os.getenv("HF_TOKEN", None),
                    help="Opsional: token HF jika repo digate")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)

    if args.filename:
        filename = args.filename
    else:
        key = args.quant.lower()
        if key not in QUANT_TO_FILENAME:
            raise SystemExit(f"Quant '{args.quant}' tidak dikenali. Pilih salah satu: {list(QUANT_TO_FILENAME.keys())}")
        filename = QUANT_TO_FILENAME[key]

    print(f"[+] Repo     : {args.repo}")
    print(f"[+] Filename : {filename}")
    print(f"[+] Output   : {os.path.abspath(args.out)}")

    # Unduh ke folder out (bukan symlink), hormati cache TRANSFORMERS_CACHE/HF_HOME jika ada
    path = hf_hub_download(
        repo_id=args.repo,
        filename=filename,
        local_dir=args.out,
        local_dir_use_symlinks=False,
        token=args.token,
        resume_download=True,
    )
    print(f"[✓] Selesai. File tersimpan di:\n    {path}")
    print("\nContoh pakai di llama-cpp-python:")
    print(f"  from llama_cpp import Llama")
    print(f"  llm = Llama(model_path=r\"{path}\", n_gpu_layers=-1)  # atau atur n_gpu_layers sesuai GPU")

if __name__ == "__main__":
    main()
