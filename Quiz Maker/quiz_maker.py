from flask import Flask, request, jsonify
from main_call import process_pdf, load_model, handle_prompt, extract_text_from_file, generate_document_hash
import sqlite3
import hashlib
import os

app = Flask(__name__)
DATABASE = 'embeddings_metadata.db'


# --- Utility Functions ---
def get_db_connection():
    """Establish and return a database connection."""
    conn = sqlite3.connect(DATABASE)
    conn.row_factory = sqlite3.Row
    return conn


# --- Quiz Generation Endpoint ---
@app.route('/generate-quiz', methods=['POST'])
def generate_quiz():
    uploaded_file = request.files['file']
    quiz_format = request.form.get('format', 'all three')  # Default to all three types if not provided
    num_questions = int(request.form.get('num_questions', 12))  # Default to 12 questions if not provided

    # Validate format
    valid_formats = ['only short', 'only true/false', 'only multiple choice', 
                     'short and true/false', 'short and multiple choice', 
                     'true/false and multiple choice', 'all three']
    if quiz_format not in valid_formats:
        return jsonify({"error": f"Invalid quiz format. Choose from {', '.join(valid_formats)}."}), 400

    # Validate number of questions
    if num_questions < 1 or num_questions > 20:
        return jsonify({"error": "Invalid number of questions. Please choose a number between 1 and 20."}), 400

    # Save File Temporarily
    os.makedirs('uploads', exist_ok=True)
    file_path = f"uploads/{uploaded_file.filename}"
    uploaded_file.save(file_path)

    # Extract text and hash document
    extracted_text = extract_text_from_file(file_path)
    document_hash = generate_document_hash(uploaded_file.filename, extracted_text)

    # Database Connection
    conn = get_db_connection()
    cursor = conn.cursor()

    # Check if the document already exists
    cursor.execute("SELECT id FROM documents WHERE document_hash = ?", (document_hash,))
    existing_document = cursor.fetchone()

    if existing_document:
        document_id = existing_document['id']
        print("✅ Document already exists. Fetching chunks directly from the database.")
    else:
        print("📄 Processing new document...")
        cursor.execute("INSERT INTO documents (name, document_hash) VALUES (?, ?)", (uploaded_file.filename, document_hash))
        document_id = cursor.lastrowid
        process_pdf(file_path, conn, document_id)
        conn.commit()

    # Fetch chunks
    cursor.execute("SELECT chunk FROM chunks WHERE document_id = ?", (document_id,))
    chunks = [row['chunk'] for row in cursor.fetchall()]

    if not chunks:
        conn.close()
        return jsonify({"error": "No chunks found for this document."}), 404

    # Load the model
    model = load_model("llama3.1")

    # Combine all chunks into a single document for quiz generation
    combined_text = "\n\n".join(chunks)

    # Create a dynamic prompt based on the chosen format
    prompt = f"Generate a quiz with exactly {num_questions} questions based on the following text:\n\n{combined_text}\n\n"

    if quiz_format == 'only multiple choice':
        prompt += "The quiz should contain only multiple-choice questions. Output format:\n" \
                  "{\n  'type': 'multiple-choice',\n  'question': 'Question text here',\n  'options': ['Option 1', 'Option 2', 'Option 3', 'Option 4'],\n  'answer': 'Correct Option'\n}"
    elif quiz_format == 'only true/false':
        prompt += "The quiz should contain only true/false questions. Output format:\n" \
                  "{\n  'type': 'true/false',\n  'question': 'Question text here',\n  'answer': 'True' or 'False'\n}"
    elif quiz_format == 'only short':
        prompt += "The quiz should contain only short answer questions. Output format:\n" \
                  "{\n  'type': 'short answer',\n  'question': 'Question text here',\n  'answer': 'Answer text here'\n}"
    elif quiz_format == 'short and true/false':
        prompt += "The quiz should contain a mix of short answer and true/false questions."
    elif quiz_format == 'short and multiple choice':
        prompt += "The quiz should contain a mix of short answer and multiple-choice questions."
    elif quiz_format == 'true/false and multiple choice':
        prompt += "The quiz should contain a mix of true/false and multiple-choice questions."
    else:  # 'all three'
        prompt += "The quiz should contain a mix of short answer, true/false, and multiple-choice questions."

    # Enforce exact number of questions
    prompt += f"\nEnsure there are exactly {num_questions} questions in the quiz."

    # Generate quiz using the model
    quiz = handle_prompt(prompt, combined_text, model, 0.7, 0.9, 600)
 
    conn.close()
    print("quiz    sdasfadf", quiz)
    return "quiz", quiz


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)
