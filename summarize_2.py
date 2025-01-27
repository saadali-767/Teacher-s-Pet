import os
import sqlite3
import hashlib
import sys
import time
from langchain.prompts import ChatPromptTemplate
from langchain_ollama import OllamaLLM
from extract_text import extract_text_from_file
from db_setup import chunk_text

DATABASE = 'embeddings_metadata.db'


# ---- Utility Functions ----
def get_db_connection():
    """Establish a connection to the SQLite database."""
    conn = sqlite3.connect(DATABASE)
    conn.row_factory = sqlite3.Row
    return conn


def generate_document_hash(document_name, content):
    """Generate a unique hash for the document based on its name and content."""
    hasher = hashlib.sha256()
    hasher.update(document_name.encode('utf-8'))
    hasher.update(content.encode('utf-8'))
    return hasher.hexdigest()


def process_pdf(pdf_path, db_conn, document_id):
    """Extract, chunk, and store text from a PDF."""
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
    """Load the Ollama language model."""
    print(f"🤖 Loading model: {model_name}")
    return OllamaLLM(model=model_name)


# ---- Fetch All Chunks ----
def fetch_all_chunks(db_conn, document_id):
    """Retrieve all chunks from the database for a specific document."""
    cursor = db_conn.cursor()
    cursor.execute("SELECT chunk FROM chunks WHERE document_id = ?", (document_id,))
    return [row[0] for row in cursor.fetchall()]


# ---- Summary Prompts ----
def general_summary_prompt(context):
    return f"""
    Provide a **well-formatted general summary** of the following document and instantly start with summary:
    
    - Use **Markdown syntax** for formatting.
    - Include headings (e.g., **## Key Points**, **## Summary Details**).
    - Highlight important information with **bold text**.
    - Ensure good spacing and readability.

    Context:
    {context}
    """


def short_summary_prompt(context):
    return f"""
    Provide a **well-formatted short summary** of the following context and keep it **half of context's length**:
    
    - Use **Markdown syntax** for formatting.
    - Include headings (e.g., **## Key Insights**).
    - Highlight key takeaways with **bold text**.
    - Ensure concise and clear language.

    Context:
    {context}
    """


def long_summary_prompt(context):
    return f"""
    Provide a **detailed and well-formatted summary** of the following context and keep it **double of context's length**:
    
    - Use **Markdown syntax** for formatting.
    - Include multiple sections with headings (e.g., **## Overview**, **## Key Details**).
    - Highlight crucial points with **bold text**.
    - Maintain logical flow and clarity.

    Context:
    {context}
    """


def simple_explanation_prompt(context):
    return f"""
    Provide a **simple explanation** of the following context:
    
    - Use **Markdown syntax** for formatting.
    - Write in plain and clear language.
    - Include headings for key sections (e.g., **## Explanation**, **## Key Takeaways**).
    - Use **bold text** for emphasis.

    Context:
    {context}
    """


def technical_explanation_prompt(context):
    return f"""
    Provide a **technical explanation** of the following context:
    
    - Use **Markdown syntax** for formatting.
    - Include technical headings (e.g., **## Technical Analysis**, **## Methodology**).
    - Highlight technical terms in **bold text**.
    - Provide clear, detailed explanations.

    Context:
    {context}
    """


def length_controlled_summary_prompt(context, length):
    return f"""
    Provide a **length-controlled and well-formatted summary** of the following context:
    
    - Use **Markdown syntax** for formatting.
    - Include clear headings and **bold text** for key points.
    - Ensure the summary is exactly **{length} lines long**.

    Context:
    {context}
    """


def abstractive_summary_prompt(context, length):
    return f"""
    Provide an **abstractive and well-formatted summary** of the following context:
    
    - Use **Markdown syntax** for formatting.
    - Include headings (e.g., **## Overview**, **## Insights**).
    - Highlight key points with **bold text**.
    - Keep the summary exactly **{length} lines long**.

    Context:
    {context}
    """


def extractive_summary_prompt(context, length):
    return f"""
    Provide an **extractive and well-formatted summary** of the following context:
    
    - Use **Markdown syntax** for formatting.
    - Extract key sentences and present them under headings.
    - Highlight critical sentences with **bold text**.
    - Keep the summary exactly **{length} lines long**.

    Context:
    {context}
    """

# ---- Summary Generation Functions ----
def generate_summary(model, context, stream_callback):
    """Generate a general summary of the document with streaming to Streamlit UI."""
    prompt = general_summary_prompt(context)
    for part in model.stream(prompt, temperature=0.7, top_p=0.9, max_length=1000):
        stream_callback(part)  # Send each streamed part to the UI
        time.sleep(0.05)
    print("\n✅ General summary complete.")


def transform_summary(model, summary_context, transformation_type, length, stream_callback):
    """Transform the summary with streaming to Streamlit UI."""
    if transformation_type == "short":
        prompt = short_summary_prompt(summary_context)
    elif transformation_type == "long":
        prompt = long_summary_prompt(summary_context)
    elif transformation_type == "simple":
        prompt = simple_explanation_prompt(summary_context)
    elif transformation_type == "technical":
        prompt = technical_explanation_prompt(summary_context)
    elif transformation_type == "length_controlled":
        prompt = length_controlled_summary_prompt(summary_context, length)
    elif transformation_type == "abstractive":
        prompt = abstractive_summary_prompt(summary_context, length)
    elif transformation_type == "extractive":
        prompt = extractive_summary_prompt(summary_context, length)
    else:
        print("❌ Invalid transformation type.")
        return
    
    for part in model.stream(prompt, temperature=0.7, top_p=0.9, max_length=1000):
        stream_callback(part)  # Send each streamed part to the UI
        time.sleep(0.05)
    print("\n✅ Transformation complete.")


# ---- Main Workflow ----
def main():
    """Main workflow for PDF summarization."""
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
    
    # Step 2: Fetch All Chunks and Combine
    chunks = fetch_all_chunks(conn, document_id)
    context = " ".join(chunks)
    
    # Step 3: Generate General Summary
    model = load_model("llama3.1")
    basic_summary = generate_summary(model, context)
    
    # Step 4: Choose Transformation
    transformation_type = input("🎯 Choose transformation (short/long/simple/technical/length_controlled/abstractive/extractive): ").strip()
    length = input("🔢 Enter length (if applicable): ").strip() if transformation_type in ["length_controlled", "abstractive", "extractive"] else None
    
    final_output = transform_summary(model, basic_summary, transformation_type, length)
 
    
    conn.close()


if __name__ == "__main__":
    main()
