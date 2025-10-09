import logging
import os
import shutil
import uuid
from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, UploadFile
import google.generativeai as genai
from pydantic import BaseModel

from custom_types import RAGSearchResult
from data_loader import load_and_chunk_pdf, embed_texts
from vector_db import QdrantStorage

load_dotenv()
logging.basicConfig(level=logging.INFO)

# --- Gemini API Configuration ---
# Using the latest stable model compatible with the Python SDK.
GEMINI_MODEL_ID = "gemini-2.5-flash"


# --- Pydantic Models for API validation ---
class QueryRequest(BaseModel):
    question: str


app = FastAPI()


# --- Core Logic Functions ---
def _search(question: str, top_k: int = 5) -> RAGSearchResult:
    """Embeds a question and searches the vector store."""
    query_vec = embed_texts([question])[0]
    store = QdrantStorage()
    found = store.search(query_vec, top_k)
    return RAGSearchResult(contexts=found["contexts"], sources=found["sources"])


def _get_llm_answer(prompt: str) -> str:
    """Calls the Google Gemini API using the official Python SDK."""
    try:
        # The SDK automatically finds the GOOGLE_API_KEY in the .env file
        genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))
        model = genai.GenerativeModel(GEMINI_MODEL_ID)
        response = model.generate_content(
            prompt,
            generation_config=genai.types.GenerationConfig(
                temperature=0.2, max_output_tokens=1024
            ),
        )

        if response.prompt_feedback.block_reason:
            reason = response.prompt_feedback.block_reason.name
            return f"The response was blocked due to: {reason}. Please try a different query."

        return response.text.strip()
    except Exception as e:
        logging.error(f"Gemini API call failed: {e}")
        raise Exception(f"Failed to get a response from the Gemini API: {e}")


# --- API Endpoints ---


@app.post("/ingest")
def ingest_pdf(file: UploadFile = File(...)):
    """API endpoint to ingest an uploaded PDF document."""
    temp_dir = "temp_uploads"
    os.makedirs(temp_dir, exist_ok=True)
    temp_file_path = os.path.join(temp_dir, file.filename)

    try:
        # Save the uploaded file temporarily
        with open(temp_file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        logging.info(f"Starting ingestion for: {file.filename}")
        chunks = load_and_chunk_pdf(temp_file_path)
        if not chunks:
            raise ValueError("No valid text chunks were extracted from the PDF.")

        logging.info(f"✅ Loaded and split into {len(chunks)} valid chunks.")

        vecs = embed_texts(chunks)
        source_id = file.filename
        ids = [
            str(uuid.uuid5(uuid.NAMESPACE_URL, f"{source_id}:{i}"))
            for i in range(len(chunks))
        ]
        payloads = [
            {"source": source_id, "text": chunks[i]} for i in range(len(chunks))
        ]

        QdrantStorage().upsert(ids, vecs, payloads)
        logging.info(f"✅ Successfully upserted {len(chunks)} vectors.")

        return {
            "status": "success",
            "message": f"Successfully ingested {len(chunks)} chunks from {file.filename}.",
        }
    except Exception as e:
        logging.error(f"Ingestion failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        # Clean up the temporary file
        if os.path.exists(temp_file_path):
            os.remove(temp_file_path)


@app.post("/query")
def query_docs(request: QueryRequest):
    """API endpoint to ask a question and get an answer."""
    try:
        found = _search(request.question)
        if not found.contexts:
            return {
                "answer": "Sorry, I couldn't find any relevant context to answer your question.",
                "sources": [],
            }

        context_block = "\n\n".join(f"- {c}" for c in found.contexts)

        prompt = f"""
Answer the following question based on the context provided.

Context:
{context_block}

Question: {request.question}
        """.strip()

        answer = _get_llm_answer(prompt)
        return {"answer": answer, "sources": found.sources}

    except Exception as e:
        logging.error(f"Query failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))

