import streamlit as st
import requests
import json
import os
from rag_engine import get_retriever

# Setup: File to store chat history
HISTORY_FILE = "chat_history.json"

def save_history(messages):
    with open(HISTORY_FILE, "w") as f:
        json.dump(messages, f)

def load_history():
    if os.path.exists(HISTORY_FILE):
        with open(HISTORY_FILE, "r") as f:
            return json.load(f)
    return []

st.title("My AI RAG Chatbot")

# 1. Initialize Retriever
if "retriever" not in st.session_state:
    st.session_state.retriever = get_retriever()

# 2. Defensive Check: Stop if the retriever could not be initialized
if st.session_state.retriever is None:
    st.error("Error: Could not initialize the RAG system. Please ensure your 'data' folder exists and contains at least one PDF file.")
    st.stop()

# 3. Load Chat History
if "messages" not in st.session_state:
    st.session_state.messages = load_history()

# 4. Sidebar: Model Controls
st.sidebar.header("Model Settings")
n_predict = st.sidebar.slider("Response Length", 10, 500, 100)
temperature = st.sidebar.slider("Creativity", 0.0, 1.0, 0.7)

# 5. Render History
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# 6. Chat Interaction
if prompt := st.chat_input("Ask a question about your documents:"):
    # Store and display user message
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        # Retrieve relevant context using the modern .invoke() method
        relevant_docs = st.session_state.retriever.invoke(prompt)
        
        context_from_docs = ""
        if relevant_docs:
            context_from_docs = "\n".join([doc.page_content for doc in relevant_docs])
            # Show sources in an expander
            with st.expander("View Sources"):
                for doc in relevant_docs:
                    st.write(doc.page_content)
        else:
            context_from_docs = "No relevant context found in documents."

        # Build prompt for the LLM
        payload = {
            "prompt": f"Context: {context_from_docs}\n\nUser Question: {prompt}\nAssistant:",
            "n_predict": n_predict,
            "temperature": temperature
        }
        
        # Send to Llama server
        try:
            response = requests.post("http://127.0.0.1:8080/completion", json=payload)
            if response.status_code == 200:
                ai_response = response.json().get('content', 'Error: Empty response.')
            else:
                ai_response = f"Server error: {response.status_code}"
            
            st.markdown(ai_response)
            st.session_state.messages.append({"role": "assistant", "content": ai_response})
            save_history(st.session_state.messages)
        except Exception as e:
            st.error(f"Failed to connect to Llama server: {e}")