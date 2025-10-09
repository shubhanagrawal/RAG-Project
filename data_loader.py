import os
import requests
from dotenv import load_dotenv
from llama_index.readers.file import PDFReader
from llama_index.core.node_parser import SentenceSplitter

# --- Hugging Face Model ---
EMBED_MODEL_ID = "BAAI/bge-small-en"
API_URL = f"https://api-inference.huggingface.co/models/{EMBED_MODEL_ID}"

# --- Sentence splitter setup ---
splitter = SentenceSplitter(chunk_size=1000, chunk_overlap=200)


def load_and_chunk_pdf(path: str) -> list[str]:
    """Loads a PDF and splits it into clean text chunks."""
    docs = PDFReader().load_data(file=path)
    texts = [d.text.strip() for d in docs if getattr(d, "text", None)]
    chunks = []

    for t in texts:
        sub_chunks = splitter.split_text(t)
        sub_chunks = [sc.strip() for sc in sub_chunks if sc.strip()]
        chunks.extend(sub_chunks)

    print(f"✅ Loaded and split into {len(chunks)} valid chunks.")
    return chunks


def clean_chunks(chunks: list[str], max_len: int = 2000) -> list[str]:
    """Removes overly long or empty chunks to avoid API errors."""
    valid_chunks = [c for c in chunks if 0 < len(c) <= max_len]
    print(f"✅ {len(valid_chunks)}/{len(chunks)} chunks kept after cleaning.")
    return valid_chunks


def embed_texts(texts: list[str]) -> list[list[float]]:
    """Generates embeddings using Hugging Face Inference API."""
    load_dotenv()
    hf_api_token = os.getenv("HUGGING_FACE_API_TOKEN")

    if not hf_api_token:
        raise ValueError("❌ Hugging Face API token not found. Add it to your .env file.")

    headers = {"Authorization": f"Bearer {hf_api_token}"}

    payload = {"inputs": texts}  # ✅ Correct format for embedding models

    try:
        response = requests.post(API_URL, headers=headers, json=payload)
        response.raise_for_status()
        data = response.json()

        # Handle expected embedding structure
        if isinstance(data, list) and all(isinstance(e, list) for e in data):
            return data
        elif isinstance(data, dict) and "embeddings" in data:
            return data["embeddings"]
        else:
            raise ValueError(f"Unexpected API response: {data}")

    except requests.exceptions.RequestException as e:
        print(f"❌ API request failed: {e}")
        print(f"Response text: {getattr(e.response, 'text', None)}")
        raise


if __name__ == "__main__":
    pdf_path = "D:\Projects\RAG-Project\Linus-Torvalds-The-Mind-Behind-Linux.pdf"  # change to your actual file

    # 1️⃣ Load and chunk the PDF
    chunks = load_and_chunk_pdf(pdf_path)

    # 2️⃣ Clean chunks
    cleaned_chunks = clean_chunks(chunks)

    print(f"🧩 First 3 chunks:\n{cleaned_chunks[:3]}")

    # 3️⃣ Generate embeddings for a few test chunks
    test_chunks = cleaned_chunks[:4]
    embeddings = embed_texts(test_chunks)

    print(f"✅ Generated {len(embeddings)} embeddings.")
    print(f"🔹 First embedding length: {len(embeddings[0])}")
