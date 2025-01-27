import streamlit as st
import sqlite3
import hashlib
import os
from main_call import (
    process_pdf, fetch_all_chunks, load_model, handle_prompt,
    rank_chunks_by_similarity, extract_text_from_file,
    generate_document_hash, handle_general_prompt
)
import time

DATABASE = 'embeddings_metadata.db'

# ---- Custom CSS for Bottom-Fixed Chat Input ----
st.markdown(
    """
    <style>
    .element-container:has(.stTextInput), .element-container:has(.stButton) {
        position: fixed;
        bottom: 0;
        background: white;
        padding: 10px 20px;
        z-index: 999;
    }
    .element-container:has(.stTextInput) {
        width: 60%;
        left: 0;
        margin-left: 740px;
    }
    .element-container:has(.stButton) {
        width: 20%;
        right: 0;
        margin-right: 120px;
    }
    .main {
        margin-bottom: 100px;
    }
    </style>
    """, 
    unsafe_allow_html=True
)

# ---- Database Connection ----
def get_db_connection():
    conn = sqlite3.connect(DATABASE)
    conn.row_factory = sqlite3.Row
    return conn

# ---- Sidebar Configuration ----
with st.sidebar:
    st.title("🤖 Model Settings")
    model_option = st.selectbox(
        'Select Model',
        ('qwen:0.5b', 'llama3.2', 'llama3.1'),
        index=2  # Default to 'LLaMA'
    )
    st.markdown("---")
    st.write("Adjust Model Settings:")
    temperature = st.slider("Temperature", 0.0, 1.0, 0.7, 0.1)
    top_p = st.slider("Top-p Sampling", 0.0, 1.0, 0.9, 0.1)
    max_length = st.slider("Max Response Length", 100, 1000, 300, 50)
    st.markdown("---")
    uploaded_file = st.file_uploader("📂 Upload a PDF or DOCX document", type=["pdf", "docx"])

# ---- Model Loading ----
@st.cache_resource
def load_selected_model(model_name: str):
    return load_model(model_name)

model = load_selected_model(model_option.lower())

# ---- Chat History Initialization ----
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# ---- Chat UI ----
st.title("💬 AI Chat Interface")

chat_container = st.container()
with chat_container:
    for entry in st.session_state.chat_history:
        if entry["role"] == "user":
            st.markdown(
                f"""
                <div style='background-color: #e8f4ff; padding: 10px; border-radius: 8px; margin: 5px 0;'>
                    <strong>🧑 User:</strong> {entry['content']}
                </div>
                """, 
                unsafe_allow_html=True
            )
        else:
            st.markdown(
                f"""
                <div style='background-color: #d1ffd6; padding: 10px; border-radius: 8px; margin: 5px 0;'>
                    <strong>🤖 AI:</strong> {entry['content']}
                </div>
                """, 
                unsafe_allow_html=True
            )

# ---- Chat Input Fixed at Bottom ----
st.markdown("---")
user_query = st.text_input("Ask your question:", key="user_input", label_visibility="collapsed")
send_button = st.button("Send", key="send_button_unique")

# ---- Streaming Response Handler ----
def stream_response(prompt, model, temperature, top_p, max_length):
    """
    Stream the response word-by-word in the Streamlit interface.
    """
    placeholder = st.empty()  # Create a placeholder for live updates
    response_text = ""  # Store generated response

    # Stream response from the model
    for token in model.stream(prompt, temperature=temperature, top_p=top_p, max_length=max_length):
        response_text += token
        placeholder.markdown(
            f"""
            <div style='background-color: #d1ffd6; padding: 10px; border-radius: 8px; margin: 5px 0;'>
                <strong>🤖 AI:</strong> {response_text}
            </div>
            """, 
            unsafe_allow_html=True
        )
        time.sleep(0.05)  # Add slight delay for smooth streaming effect

    return response_text

# ---- Handle Query ----
if send_button and user_query:
    st.session_state.chat_history.append({"role": "user", "content": user_query})
    
    if uploaded_file:
        os.makedirs('uploads', exist_ok=True)
        file_path = f"uploads/{uploaded_file.name}"
        with open(file_path, "wb") as f:
            f.write(uploaded_file.getbuffer())
        
        extracted_text = extract_text_from_file(file_path)
        document_hash = generate_document_hash(uploaded_file.name, extracted_text)
        
        conn = get_db_connection()
        cursor = conn.cursor()
        
        cursor.execute("SELECT id FROM documents WHERE document_hash = ?", (document_hash,))
        existing_document = cursor.fetchone()
        
        if existing_document:
            document_id = existing_document['id']
        else:
            cursor.execute(
                "INSERT INTO documents (name, document_hash) VALUES (?, ?)",
                (uploaded_file.name, document_hash)
            )
            document_id = cursor.lastrowid
            process_pdf(file_path, conn, document_id)
            conn.commit()
        
        cursor.execute("SELECT chunk FROM chunks WHERE document_id = ?", (document_id,))
        chunks = [row['chunk'] for row in cursor.fetchall()]
        
        if chunks:
            ranked_chunks = rank_chunks_by_similarity(user_query, chunks, top_k=5)
            context_text = " ".join(ranked_chunks)
            prompt = f"Answer the question based on the following context:\n\n{context_text}\n\nQuestion: {user_query}"
        else:
            prompt = f"Question: {user_query}"
        
        conn.close()
    else:
        # Fallback prompt without document context
        prompt = f"Question: {user_query}"
    
    # Stream response directly
    response = stream_response(
        prompt=prompt,
        model=model,
        temperature=temperature,
        top_p=top_p,
        max_length=max_length
    )
    
    st.session_state.chat_history.append({"role": "bot", "content": response})
    st.session_state["temp_user_input"] = ""
    st.rerun()

# ---- Footer ----
st.sidebar.markdown("---")
st.sidebar.markdown("Developed by Simra Rizwan & Saad Ali")
