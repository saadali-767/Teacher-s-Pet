import os
import sqlite3
import hashlib
import sys
import time
from transformers import pipeline
from langchain.prompts import ChatPromptTemplate
from langchain_ollama import OllamaLLM
from concurrent.futures import ThreadPoolExecutor, as_completed
from extract_text import extract_text_from_file
from db_setup import chunk_text
import torch
DATABASE = 'embeddings_metadata.db'

# Initialize BART summarizer with GPU if available
CACHE_DIR = os.path.expanduser("C:/Users/user/.cache/huggingface/hub/models--sshleifer--distilbart-cnn-12-6")


BART_SUMMARIZER = pipeline(
    "summarization",
    model="sshleifer/distilbart-cnn-12-6",
    device=0 if torch.cuda.is_available() else -1,
    cache_dir=CACHE_DIR
)

# ---- Utility Functions ----
def get_db_connection():
    conn = sqlite3.connect(DATABASE)
    conn.row_factory = sqlite3.Row
    return conn


def generate_document_hash(document_name, content):
    """Generate a unique hash for the document based on name and content."""
    hasher = hashlib.sha256()
    hasher.update(document_name.encode('utf-8'))
    hasher.update(content.encode('utf-8'))
    return hasher.hexdigest()


def process_pdf(pdf_path, db_conn, document_id):
    """Extract text from PDF, chunk it, and store it in the database."""
    if not os.path.exists(pdf_path):
        print(f"❌ Error: PDF file '{pdf_path}' not found.")
        return
    
    print("📄 Extracting text from PDF...")
    extracted_text = extract_text_from_file(pdf_path)
    
    print("🔄 Chunking text and storing in database...")
    chunks = chunk_text(extracted_text, max_tokens=500, overlap=50)
    
    cursor = db_conn.cursor()
    for chunk in chunks:
        cursor.execute(
            "INSERT INTO chunks (document_id, chunk) VALUES (?, ?)",
            (document_id, chunk)
        )
    db_conn.commit()
    print("✅ PDF processing complete: Text extracted, chunked, and stored in DB.")


# ---- Load Language Model ----
def load_model(model_name: str):
    """Load the language model."""
    print(f"🤖 Loading model: {model_name}")
    return OllamaLLM(model=model_name)


# ---- Fetch Chunks ----
def fetch_all_chunks(db_conn, document_id):
    """Fetch all chunks from the database."""
    cursor = db_conn.cursor()
    cursor.execute("SELECT chunk FROM chunks WHERE document_id = ?", (document_id,))
    return [row[0] for row in cursor.fetchall()]


# ---- Parallel Chunk Summarization with BART ----
def summarize_chunk_with_bart(chunk):
    """Summarize a single chunk using BART."""
    try:
        summary = BART_SUMMARIZER(chunk, max_length=50, min_length=10, do_sample=False)
        return summary[0]['summary_text']
    except Exception as e:
        print(f"⚠️ Error summarizing chunk: {e}")
        return chunk  # Fallback to original chunk


def summarize_with_bart_parallel(chunks, max_workers=8):
    """Summarize chunks in parallel batches."""
    summarized_chunks = []
    print("🔄 Summarizing chunks with BART using parallel processing...")
    
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(summarize_chunk_with_bart, chunk): i for i, chunk in enumerate(chunks)}
        for future in as_completed(futures):
            try:
                summarized_chunks.append(future.result())
            except Exception as e:
                print(f"⚠️ Error processing batch: {e}")
    
    print("✅ Parallel chunk summarization complete.")
    return summarized_chunks


# ---- Final Summary Prompts ----
def final_summary_prompt(context, summary_type, complexity):
    return f"""
    Combine the following summarized content into a cohesive {summary_type} summary:
    Complexity: {complexity}
    Context:
    {context}
    Ensure clarity, logical flow, and a structured presentation of the key ideas.
    """


# ---- Final Summarization with Ollama ----
def generate_final_summary(model, summarized_context, summary_type, complexity):
    """Generate a final summary using Ollama."""
    print("📝 Generating final summary with Ollama...")
    prompt = final_summary_prompt(summarized_context, summary_type, complexity)
    
    final_summary = ""
    for part in model.stream(prompt, temperature=0.7, top_p=0.9, max_length=2000):
        sys.stdout.write(part)
        sys.stdout.flush()
        final_summary += part
        time.sleep(0.05)
    
    print("\n✅ Final summary complete.")
    return final_summary


# ---- Main Workflow ----
def main():
    conn = get_db_connection()
    cursor = conn.cursor()
    
    # Step 1: File Upload and Processing
    pdf_path = input("📂 Enter the path to your PDF file: ").strip()
    extracted_text = extract_text_from_file(pdf_path)
    document_hash = generate_document_hash(os.path.basename(pdf_path), extracted_text)
    
    cursor.execute("SELECT id FROM documents WHERE document_hash = ?", (document_hash,))
    existing_document = cursor.fetchone()
    
    if existing_document:
        document_id = existing_document['id']
        print("✅ Document already exists in the database.")
    else:
        print("📄 Processing new document...")
        cursor.execute(
            "INSERT INTO documents (name, document_hash) VALUES (?, ?)",
            (os.path.basename(pdf_path), document_hash)
        )
        document_id = cursor.lastrowid
        process_pdf(pdf_path, conn, document_id)
    
    # Step 2: Fetch and Summarize Chunks with BART
    chunks = fetch_all_chunks(conn, document_id)
    summarized_chunks = summarize_with_bart_parallel(chunks)
    
    # Step 3: Generate Final Summary with Ollama
    summarized_context = " ".join(summarized_chunks)
    model = load_model("llama3.1")
    
    summary_type = input("📊 Choose summary type (short/long/extractive/abstractive): ").strip()
    complexity = input("🎨 Choose complexity (simple/technical): ").strip()
    final_summary = generate_final_summary(model, summarized_context, summary_type, complexity)
    
    print("\n📊 Final Summary:\n", final_summary)
    conn.close()


if __name__ == "__main__":
    main()
