import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import SentenceTransformerEmbeddings
from langchain_community.vectorstores import Chroma

def get_retriever():
    embeddings = SentenceTransformerEmbeddings(model_name="all-MiniLM-L6-v2")
    persist_dir = "./chroma_db"

    # Load existing database if it exists
    if os.path.exists(persist_dir):
        vector_db = Chroma(persist_directory=persist_dir, embedding_function=embeddings)
    else:
        # Process files only if database doesn't exist
        data_folder = "data"
        all_chunks = []
        
        if os.path.exists(data_folder):
            for filename in os.listdir(data_folder):
                if filename.endswith(".pdf"):
                    loader = PyPDFLoader(os.path.join(data_folder, filename))
                    docs = loader.load()
                    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
                    all_chunks.extend(splitter.split_documents(docs))
        
        if not all_chunks:
            return None
            
        vector_db = Chroma.from_documents(
            all_chunks, 
            embeddings, 
            persist_directory=persist_dir
        )
        
    return vector_db.as_retriever()