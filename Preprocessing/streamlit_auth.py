import streamlit as st

# In-memory credentials (for demo purposes)
USER_CREDENTIALS = {
    "admin": "password123",
    "user1": "user1pass"
}

# Authentication state
if 'authenticated' not in st.session_state:
    st.session_state.authenticated = False

def login(username, password):
    if username in USER_CREDENTIALS and USER_CREDENTIALS[username] == password:
        st.session_state.authenticated = True
    else:
        st.error("Invalid credentials. Please try again.")

if not st.session_state.authenticated:
    st.title("Login")
    username = st.text_input("Username")
    password = st.text_input("Password", type="password")
    if st.button("Login"):
        login(username, password)
else:
    st.success("Welcome! You are now logged in.")
    st.title("Chatbot Page")
    # Chatbot UI and logic here
    user_input = st.text_input("Your Message")
    if st.button("Send"):
        # Simulated response
        st.text_area("Chatbot Response", value=f"You said: {user_input}", height=100)
