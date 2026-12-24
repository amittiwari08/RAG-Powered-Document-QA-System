"""Optional: download the local language model before the first start."""

from app.generation.llm_chain import download_local_model

if __name__ == "__main__":
    print("Downloading the model if it isn't here yet. It is over 1 GB...")
    print("Ready at", download_local_model())
