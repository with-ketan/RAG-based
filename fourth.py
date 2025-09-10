import pinecone
from langchain.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
import streamlit as st
from dotenv import load_dotenv
import os
from langchain_google_genai import GoogleGenerativeAI, GoogleGenerativeAIEmbeddings
load_dotenv()
from pinecone import Pinecone, ServerlessSpec
# Step 1: Initialize Pinecone
pc = Pinecone(api_key=os.environ.get("PINECONE_API_KEY"))
index_name = "pdf-qa-rag"

# Create a Pinecone client instance
# client = pinecone.Client()

# Check if index exists using the client instance
# if index_name in client.list_indexes():
#     client.delete_index(index_name)

# Create the index if not exists
if index_name not in pc.list_indexes().names():
    pc.create_index(
        name=index_name,
        dimension=1536,  # Correct dimension for text-embedding-ada-002
        metric="cosine",
        spec=ServerlessSpec(cloud="aws", region="us-west-2")
    )
pc.delete_index(index_name)

index = pc.Index(index_name)
print(f"Index '{index_name}' is ready.")
# Step 2: Embedding Model
embedding = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-exp-03-07")

# Step 3: Ingest PDF Data
def ingest_pdf(pdf_path):
    loader = PyPDFLoader(pdf_path)
    documents = loader.load()
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=512, chunk_overlap=20)
    docs = text_splitter.split_documents(documents)
    for doc_id, doc in enumerate(docs):
        embedding_vector = embedding.embed_query(doc.page_content)
        index.upsert([(str(doc_id), embedding_vector, {"text": doc.page_content})])
    print("PDF data ingested successfully.")

# Step 4: Querying the Index
def retrieve(query):
    query_vector = embedding.embed_query(query)
    response = index.query(queries=[query_vector], top_k=3, include_metadata=True)
    results = [match["metadata"]["text"] for match in response["matches"]]
    return results

# Step 5: Generate Response
llm = GoogleGenerativeAI(model="gemini-2.0-flash")
def generate_response(query):
    retrieved_docs = retrieve(query)
    context = "\n".join(retrieved_docs)
    prompt = f"Context: {context}\nQuestion: {query}\nAnswer:"
    return llm(prompt)

# Streamlit UI
st.title("PDF QA Chatbot with RAG")
uploaded_file = st.file_uploader("Upload PDF", type=["pdf"])
user_query = st.text_input("Ask a question:")

if uploaded_file:
    # Save the uploaded file temporarily
    with open("uploaded.pdf", "wb") as f:
        f.write(uploaded_file.getbuffer())
    # Pass the saved file path to the ingest function
    ingest_pdf("uploaded.pdf")
    st.write("PDF uploaded and processed.")

if user_query:
    answer = generate_response(user_query)
    st.write(f"Answer: {answer}")
