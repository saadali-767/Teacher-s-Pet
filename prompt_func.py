from langchain.prompts import ChatPromptTemplate
import streamlit as st

def handle_prompt(query_text: str, context_text: str, temperature: float, top_p: float, max_length: int):
    """Handle the query and stream the model response word-by-word."""
    PROMPT_TEMPLATE = """
    Answer the question based only on the following context:

    {context}

    ---

    Answer the question based on the above context: {question}
    """
    from langchain.prompts import ChatPromptTemplate

    prompt_template = ChatPromptTemplate.from_template(PROMPT_TEMPLATE)
    prompt = prompt_template.format(context=context_text, question=query_text)
    print("📝 Generating response...\n")

    try:
        # Ensure streaming from the model
        model = st.session_state.model
        for part in model.stream(prompt, temperature=temperature, top_p=top_p, max_length=max_length):
            yield part  # Yield each token from the model
    except Exception as e:
        print(f"❌ Error during response streaming: {e}")
        yield "Error generating response."


def handle_general_prompt(query_text: str, temperature: float, top_p: float, max_length: int):
    """Handle a general query with streaming support."""
    PROMPT_TEMPLATE = """
    Answer the question:

    {question}
    """
    prompt_template = ChatPromptTemplate.from_template(PROMPT_TEMPLATE)
    prompt = prompt_template.format(question=query_text)
    
    try:
        # Ensure model.stream() yields chunks
        model = st.session_state.model
        for part in model.stream(prompt, temperature=temperature, top_p=top_p, max_length=max_length):
            if part:  # Ensure chunk is not None or empty
                yield part
    except Exception as e:
        print(f"Error while streaming general prompt: {e}")
        yield "An error occurred while generating the response."