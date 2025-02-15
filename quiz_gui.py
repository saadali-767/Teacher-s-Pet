
import streamlit as st
import sqlite3
import os
import traceback
import time
from main_call import (
    process_pdf, extract_text_from_file, generate_document_hash, handle_prompt,
    load_model
)

# Streamlit app title
st.title("📚 Quiz Generator")
st.title("")

# Sidebar for user inputs
st.sidebar.header("🔧 Quiz Configuration")

# File upload in the sidebar
uploaded_file = st.sidebar.file_uploader("📂 Upload a PDF document", type=["pdf"])

# Quiz format selection
quiz_format = st.sidebar.selectbox(
    "🎯 Select the quiz format",
    [
        "only multiple choice",
        "only true/false",
        "only short",
        "short and true/false",
        "short and multiple choice",
        "true/false and multiple choice",
        "all three"
    ]
)

# Number of questions
num_questions = st.sidebar.number_input(
    "📝 Enter the number of questions (1-20)", min_value=1, max_value=20, value=12
)

# Streaming response function
def stream_response(prompt, model, temperature=0.7, top_p=0.9, max_length=600):
    """
    Stream the quiz response token-by-token to the user.
    """
    placeholder = st.empty()  # Create a placeholder for streaming
    response_text = ""

    # Stream response from the model
    for token in model.stream(prompt, temperature=temperature, top_p=top_p, max_length=max_length):
        response_text += token
        placeholder.markdown(
            f"""
            <div style='background-color: #d1ffd6; padding: 10px; border-radius: 8px; margin: 5px 0;'>
                <strong>🤖 Generating Quiz :</strong><br> {response_text}
            </div>
            """,
            unsafe_allow_html=True
        )
        time.sleep(0.05)  # Slight delay for smoother streaming

    return response_text

# Submit button in the sidebar
if st.sidebar.button("🚀 Generate Quiz"):
    if uploaded_file is None:
        st.error("❗ Please upload a PDF document.")
    else:
        try:
            # Save the uploaded file
            os.makedirs('uploads', exist_ok=True)
            file_path = f"uploads/{uploaded_file.name}"
            with open(file_path, "wb") as f:
                f.write(uploaded_file.getvalue())

            # Extract text and generate document hash
            extracted_text = extract_text_from_file(file_path)
            document_hash = generate_document_hash(uploaded_file.name, extracted_text)

            # Load the model
            model = load_model("llama3.1")

            # Create the prompt for quiz generation
            prompt = (
                f"Generate a quiz with exactly {num_questions} questions following specifications:\n"
                f"- Format: only multiple choice\n"
                f"- Number of questions: {num_questions}\n\n"
                f"Instructions/Guidelines:\n"
                f". DO NOT GIVE EXTRA EXPLANATION . JUST START DIRECTLY WITH QUESTIONS\n\n"
                f"For multiple-choice questions, list each question followed by numbered answer options with each option in a separate line, and mark the correct answer with '✅ Answer: <answer>' in a separate line.\n"
                f"Number all questions in bold.\n\n"
                f"Quiz source text:\n{extracted_text}"
            )

            # Stream quiz response
            quiz_text = stream_response(
                prompt=prompt,
                model=model,
                temperature=0.7,
                top_p=0.9,
                max_length=600
            )

            st.success("🎉 Quiz Generated Successfully!")
        except Exception as e:
            st.error(f"❗ An error occurred: {str(e)}")