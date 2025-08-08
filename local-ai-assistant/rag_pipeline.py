# rag_pipeline.py
import os
import fitz  # PyMuPDF
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np

# Load embedding model
embed_model = SentenceTransformer('all-MiniLM-L6-v2')

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.llms import Ollama
from langchain.chains import RetrievalQA

def run_rag_pipeline(pdf_path):
    # 1. Load the PDF
    loader = PyPDFLoader(pdf_path)
    documents = loader.load()

    # 2. Split the text into chunks
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    texts = text_splitter.split_documents(documents)

    # 3. Generate embeddings
    embedding_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    vectorstore = FAISS.from_documents(texts, embedding_model)

    # 4. Load Mistral from Ollama
    llm = Ollama(model="mistral")

    # 5. Create the RAG pipeline
    qa_chain = RetrievalQA.from_chain_type(llm=llm, retriever=vectorstore.as_retriever())

    # 6. Run a sample question (you can change this in app.ipynb)
    query = "Summarize the content of the PDF."
    result = qa_chain.run(query)

    return result

# Load PDF and return text
def extract_text_from_pdf(pdf_path):
    doc = fitz.open(pdf_path)
    text = ""
    for page in doc:
        text += page.get_text()
    return text

# Chunk text
def chunk_text(text, chunk_size=500):
    return [text[i:i+chunk_size] for i in range(0, len(text), chunk_size)]

# Embed documents
def embed_chunks(chunks):
    embeddings = embed_model.encode(chunks)
    return embeddings

# Build vector index
def build_faiss_index(embeddings):
    dim = embeddings.shape[1]
    index = faiss.IndexFlatL2(dim)
    index.add(embeddings)
    return index

# Get top-k similar chunks
def retrieve_similar_chunks(query, chunks, embeddings, index, k=3):
    query_vec = embed_model.encode([query])
    D, I = index.search(query_vec, k)
    return [chunks[i] for i in I[0]]
