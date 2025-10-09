import streamlit as st
import os
import requests
import io

# --- Configuration ---
FASTAPI_URL = "http://127.0.0.1:8000"

# --- Streamlit User Interface ---
st.set_page_config(layout="wide")
st.title("📄🤖 RAG Pipeline with File Upload")
st.write(
    "This app allows you to upload and ingest PDF documents, then ask questions about them. "
    "Ensure your FastAPI backend is running in a separate terminal."
)
st.markdown("---")

# --- PART 1: INGESTION ---
st.header("Step 1: Ingest a Document")
st.write("Upload a PDF file to be ingested and vectorized.")

# --- THE FIX IS HERE ---
# Changed from text_input to file_uploader for a better user experience.
uploaded_file = st.file_uploader("Choose a PDF file", type="pdf")

if st.button("Ingest PDF"):
    if uploaded_file is not None:
        with st.spinner("Processing PDF... This may take a moment."):
            try:
                # We send the file content directly to the backend.
                files = {"file": (uploaded_file.name, uploaded_file.getvalue(), "application/pdf")}
                response = requests.post(f"{FASTAPI_URL}/ingest", files=files)
                response.raise_for_status()  # Raises an error for bad responses

                result = response.json()
                st.success(f"✅ {result.get('message', 'Successfully processed document!')}")

            except requests.exceptions.HTTPError as e:
                try:
                    error_detail = e.response.json().get("detail", e.response.text)
                    st.error(f"Failed to ingest document: {error_detail}")
                except Exception:
                    st.error(f"Failed to ingest document: {e.response.status_code} {e.response.reason}")
            except requests.exceptions.RequestException as e:
                st.error(f"Failed to connect to the backend: {e}")
                st.info("Is your FastAPI server running? (run: `uvicorn main:app --reload`)")

    else:
        st.warning("Please upload a PDF file.")


# --- PART 2: QUERYING ---
st.markdown("---")
st.header("Step 2: Query Your Documents")
st.write("Once a document has been ingested, you can ask questions about its content.")

question = st.text_input(
    "Ask a question",
    placeholder="e.g., What is the main concept discussed in the document?",
    label_visibility="collapsed"
)

if st.button("Get Answer"):
    if question:
        with st.spinner("Thinking..."):
            try:
                response = requests.post(f"{FASTAPI_URL}/query", json={"question": question})
                response.raise_for_status()
                
                result = response.json()
                st.success("Answer")
                st.write(result.get("answer"))
                
                st.info("Sources")
                st.json(result.get("sources", []))

            except requests.exceptions.HTTPError as e:
                try:
                    error_detail = e.response.json().get("detail", e.response.text)
                    st.error(f"Could not get an answer: {error_detail}")
                except Exception:
                    st.error(f"Could not get an answer: {e.response.status_code} {e.response.reason}")
            except requests.exceptions.RequestException as e:
                st.error(f"Could not connect to the backend: {e}")
                st.info("Is your FastAPI server running?")
    else:
        st.warning("Please enter a question.")

