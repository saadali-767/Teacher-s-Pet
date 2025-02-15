from flask import Flask, request, jsonify
from main_call import (
    process_pdf, fetch_all_chunks, load_model, handle_prompt, rank_chunks_by_similarity,
    extract_text_from_file, generate_document_hash, handle_general_prompt
)
import sqlite3
import hashlib
import os

app = Flask(__name__)
DATABASE = 'embeddings_metadata.db'


def get_db_connection():
    """Establish and return a database connection."""
    conn = sqlite3.connect(DATABASE)
    conn.row_factory = sqlite3.Row
    return conn


@app.route('/process-and-ask', methods=['POST'])
def process_and_ask():
    uploaded_file = request.files.get('file')  # Safely get the file (may be None)
    query = request.form.get('question')
    
    if not query:
        return jsonify({"error": "Missing 'question' parameter."}), 400

    # Default model settings (these can be adjusted as needed)
    model = load_model("llama3.1")
    temperature = 0.7
    top_p = 0.9
    max_length = 300

    if uploaded_file:
        # Save the uploaded file temporarily
        os.makedirs('uploads', exist_ok=True)
        file_path = f"uploads/{uploaded_file.filename}"
        uploaded_file.save(file_path)

        # Extract text and generate document hash
        extracted_text = extract_text_from_file(file_path)
        document_hash = generate_document_hash(uploaded_file.filename, extracted_text)

        # Database connection
        conn = get_db_connection()
        cursor = conn.cursor()

        # Check for existing document
        cursor.execute("SELECT id FROM documents WHERE document_hash = ?", (document_hash,))
        existing_document = cursor.fetchone()

        if existing_document:
            document_id = existing_document['id']
        else:
            # Insert new document if it doesn't already exist
            cursor.execute(
                "INSERT INTO documents (name, document_hash) VALUES (?, ?)",
                (uploaded_file.filename, document_hash)
            )
            document_id = cursor.lastrowid
            process_pdf(file_path, conn, document_id)
            conn.commit()

        # Fetch chunks for the document
        cursor.execute("SELECT chunk FROM chunks WHERE document_id = ?", (document_id,))
        chunks = [row['chunk'] for row in cursor.fetchall()]
        conn.close()

        if not chunks:
            return jsonify({"error": "No chunks found for this document."}), 404

        # Rank chunks and generate a context-based response
        ranked_chunks = rank_chunks_by_similarity(query, chunks, top_k=5)
        context_text = " ".join(ranked_chunks)
        response = handle_prompt(query, context_text, model, temperature, top_p, max_length)
    else:
        # No file provided: Handle general prompt
        response = handle_general_prompt(query, model, temperature, top_p, max_length)

    return jsonify({"response": response})


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)
