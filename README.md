# Local PDF RAG Chatbot (`llama.cpp` + LangChain + Chroma + Streamlit)

A local Retrieval-Augmented Generation (RAG) chatbot that answers questions grounded in PDF documents using a persisted `Chroma` vector store, Hugging Face sentence embeddings (`all-MiniLM-L6-v2`), a local `llama.cpp` HTTP server, and a `Streamlit` interface.

## Architecture & Workflow

1. **Document Ingestion (`rag_engine.py`):** Loads `.pdf` files from `./data` using `PyPDFLoader`, splits text into 500-character chunks (`chunk_overlap=50`) with `RecursiveCharacterTextSplitter`, embeds chunks via `SentenceTransformerEmbeddings(model_name="all-MiniLM-L6-v2")`, and persists the index in `./chroma_db`. If `./chroma_db` already exists, it loads the existing vector database directly.
2. **Retrieval & Generation (`app.py`):** Queries the Chroma retriever for relevant document chunks, displays retrieved passages in an expandable **View Sources** section, sends the grounded prompt to `[http://127.0.0.1:8080/completion](http://127.0.0.1:8080/completion)` with adjustable **Response Length** (`n_predict`) and **Creativity** (`temperature`), and saves conversation logs to `chat_history.json`.
3. **Standalone CLI Client (`simple_client.py`):** Provides a lightweight terminal chat loop connected to `[http://127.0.0.1:8080/completion](http://127.0.0.1:8080/completion)` without document retrieval, appending logs to `chat_history.txt`.

## Project Structure

```text
├── app.py              # Streamlit web interface, source viewer, and JSON chat history
├── rag_engine.py       # PDF ingestion, text chunking, embeddings, and Chroma retriever
├── simple_client.py    # Minimal terminal chat client for the local llama.cpp server
├── requirements.txt    # Python package dependencies
├── .gitignore          # Excludes caches, vector store, models, and local chat logs
└── README.md           # Project documentation
```

## Setup & Running Locally

### 1. Install Python Dependencies
```bash
pip install -r requirements.txt
```

### 2. Start the Local `llama.cpp` Server
Build `llama.cpp` and launch `llama-server` with a `.gguf` instruction model listening on `127.0.0.1:8080`:
```bash
build\bin\Release\llama-server.exe -m "path\to\model.gguf" --host 127.0.0.1 --port 8080
```

### 3. Add PDFs & Launch the Streamlit App
Create a `data/` folder in the project root, place at least one `.pdf` file inside it, and run:
```bash
streamlit run app.py
```

## Repository Hygiene
Large artifacts (`llama.cpp/`, `build/`, `*.gguf`, `chroma_db/`) and local conversation logs (`chat_history.json`, `chat_history.txt`) are excluded via `.gitignore`.