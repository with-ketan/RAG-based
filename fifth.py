import streamlit as st
from langchain.chains import RetrievalQA
from langchain.document_loaders import PyPDFLoader
from langchain_google_genai import GoogleGenerativeAI,GoogleGenerativeAIEmbeddings
from langchain_pinecone import PineconeVectorStore
from pinecone.grpc import PineconeGRPC as Pinecone
from pinecone import ServerlessSpec
import tempfile
from dotenv import load_dotenv
import os

load_dotenv()
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
# Upload PDF document
uploaded_file = st.file_uploader("Upload a PDF file", type=["pdf"])

if uploaded_file:
    # Save the uploaded file to a temporary file
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as temp_file:
        temp_file.write(uploaded_file.getbuffer())
        temp_path = temp_file.name

    # Load the PDF document
    try:
        loader = PyPDFLoader(temp_path)
        documents = loader.load()
        st.write("**PDF Loaded:**", uploaded_file.name)
    except Exception as e:
        st.error(f"Error loading PDF: {e}")

    # Initialize LLM and Embeddings
    try:
        llm = GoogleGenerativeAI(model="gemini-2.0-flash",google_api_key=GOOGLE_API_KEY)
        embeddings=GoogleGenerativeAIEmbeddings(model="models/text-embedding-004")

        # Create vector store and add documents
        pc = Pinecone(api_key=PINECONE_API_KEY)

        index_name = "ragqa"
        if not pc.has_index(index_name):
            pc.create_index(
                name=index_name,
                vector_type="dense",
                dimension=768,
                metric="cosine",
                spec=ServerlessSpec(
                    cloud="aws",
                    region="us-east-1"
                ),
                deletion_protection="disabled",
                tags={
                    "environment": "development"
                }
            )    
        vectorstore = PineconeVectorStore.from_documents(
            documents, embedding=embeddings,index_name=index_name
        )


        # Set up retrieval-based QA
        qa_chain = RetrievalQA.from_chain_type(
            llm=llm,
            retriever=vectorstore.as_retriever(),
            chain_type="stuff")

        # User query input
        query = st.text_input("Enter your query:")

        if query:
            # Generate response
            try:
                result = qa_chain.run(query)
                st.write("**Answer:**", result)
            except Exception as e:
                st.error(f"Error during query processing: {e}")
    except Exception as e:
        st.error(f"Error initializing LLM or embeddings: {e}")