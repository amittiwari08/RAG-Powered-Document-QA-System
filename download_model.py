# download_model.py
# Run this once, manually, before starting the app for the first time:
#     python download_model.py
import os
import shutil
from huggingface_hub import hf_hub_download
from app.config import LLM_MODEL_PATH, LLM_REPO_ID, LLM_SOURCE_FILENAME


def main():
    target_dir = os.path.dirname(LLM_MODEL_PATH)
    os.makedirs(target_dir, exist_ok=True)

    if os.path.exists(LLM_MODEL_PATH):
        size_mb = os.path.getsize(LLM_MODEL_PATH) / (1024 * 1024)
        print(f"Model already present at: {LLM_MODEL_PATH} ({size_mb:.0f} MB)")
        print("Nothing to do. Delete this file first if you want to re-download.")
        return

    print(f"Downloading {LLM_SOURCE_FILENAME} (~2 GB)... this will take a few minutes.")
    downloaded_path = hf_hub_download(
        repo_id=LLM_REPO_ID,
        filename=LLM_SOURCE_FILENAME,
        local_dir=target_dir,
    )

    if os.path.abspath(downloaded_path) != os.path.abspath(LLM_MODEL_PATH):
        shutil.move(downloaded_path, LLM_MODEL_PATH)

    print(f"Done. Model ready at: {LLM_MODEL_PATH}")


if __name__ == "__main__":
    main()
