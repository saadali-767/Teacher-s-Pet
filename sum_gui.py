import streamlit as st
import os
import sqlite3
import time
from summarize_2 import (
    get_db_connection, generate_document_hash, process_pdf,
    fetch_all_chunks, load_model, generate_summary, transform_summary
)
from extract_text import extract_text_from_file

# ---- Streamlit Configuration ----
st.set_page_config(
    page_title="PDF Summarizer",
    layout="wide"
)

# Initialize session state variables if not already set
if "general_summary" not in st.session_state:
    st.session_state.general_summary = ""

if "final_summary" not in st.session_state:
    st.session_state.final_summary = ""

# Sidebar: Upload and Preferences
with st.sidebar:
    st.title("📚 PDF Summarization Tool")
    uploaded_file = st.file_uploader("📂 Upload a PDF File", type=["pdf"])
    
    st.subheader("📝 Preferences")
    summary_type = st.selectbox(
        "Select Summary Type",
        ["short", "long", "simple", "technical", "length_controlled", "abstractive", "extractive"]
    )
    length = st.text_input(
        "Specify Length (if applicable, e.g., 5 lines)", 
        "") if summary_type in ["length_controlled", "abstractive", "extractive"] else None

# ---- Main App Content ----
st.title("📄 Document Summary")

# Database Connection
conn = get_db_connection()

# ---- Step 1: File Upload and Processing ----
if uploaded_file:
    pdf_path = f"./temp/{uploaded_file.name}"
    os.makedirs("temp", exist_ok=True)
    with open(pdf_path, "wb") as f:
        f.write(uploaded_file.getbuffer())
    st.success("✅ File uploaded successfully!")

    # Process PDF
    extracted_text = extract_text_from_file(pdf_path)
    document_hash = generate_document_hash(uploaded_file.name, extracted_text)
    
    cursor = conn.cursor()
    cursor.execute("SELECT id FROM documents WHERE document_hash = ?", (document_hash,))
    existing_document = cursor.fetchone()
    
    if existing_document:
        document_id = existing_document['id']
    else:
        st.info("📄 Processing new document...")
        cursor.execute(
            "INSERT INTO documents (name, document_hash) VALUES (?, ?)",
            (uploaded_file.name, document_hash)
        )
        document_id = cursor.lastrowid
        process_pdf(pdf_path, conn, document_id)
    
    # Fetch Chunks and Prepare Context
    chunks = fetch_all_chunks(conn, document_id)
    context = " ".join(chunks)
    model = load_model("llama3.1")

    # ---- Step 2: General Summary Streaming ----
    st.subheader("📊 General Summary")
    general_summary_placeholder = st.empty()

    def general_summary_callback(part):
       st.session_state.general_summary += part
       general_summary_placeholder.markdown(st.session_state.general_summary, unsafe_allow_html=True)




    if st.button("Generate General Summary"):
        st.session_state.general_summary = ""  # Reset before generation
        with st.spinner("📝 Generating General Summary..."):
            generate_summary(model, context, general_summary_callback)
        st.success("✅ General Summary Completed!")

    # Display the generated general summary
    if st.session_state.general_summary:
        st.text_area("General Summary Output", st.session_state.general_summary, height=200)

    # ---- Step 3: Final Summary Based on Preferences ----
    st.subheader("🎯 Final Summary Based on Preferences")
    final_summary_placeholder = st.empty()

    def final_summary_callback(part):
       st.session_state.final_summary += part
       final_summary_placeholder.markdown(st.session_state.final_summary, unsafe_allow_html=True)

    if st.button("Generate Final Summary"):
        st.session_state.final_summary = ""  # Reset before generation
        with st.spinner("📝 Generating Final Summary..."):
            if summary_type == "length_controlled" and not length:
                st.error("⚠️ Please specify a valid length for length-controlled summary.")
            else:
                transform_summary(model, st.session_state.general_summary, summary_type, length, final_summary_callback)
        st.success("✅ Final Summary Completed!")

    # Display the final summary
    if st.session_state.final_summary:
        st.text_area("Final Summary Output", st.session_state.final_summary, height=200)

    conn.close()
