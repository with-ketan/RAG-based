import streamlit as st
from dotenv import load_dotenv
import os
from langchain.chains import RetrievalQA
from langchain.document_loaders import PyPDFLoader
from langchain.vectorstores import Pinecone
import pinecone

import tempfile
from langchain_google_genai import GoogleGenerativeAI, GoogleGenerativeAIEmbeddings

load_dotenv()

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
        llm = GoogleGenerativeAI(model="gemini-2.0-flash")
        embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-exp-03-07")

        # Initialize Pinecone
        pinecone.init(
            api_key=os.getenv("PINECONE_API_KEY"), 
            environment="us-west-2"  # Replace with your actual environment
        )

        # Check if index exists, if not, create it
        index_name = "my_index"
        if index_name not in pinecone.list_indexes():
            pinecone.create_index(
                name=index_name,
                dimension=1536,
                metric="euclidean"
            )
        
        # Connect to the index
        index = pinecone.Index(index_name)

        # Create the vector store and add documents
        vectorstore = Pinecone.from_texts(
            [doc.page_content for doc in documents],
            embeddings,
            index_name=index_name
        )

        st.write("**Vector store created successfully.**")

        # Set up retrieval-based QA
        qa_chain = RetrievalQA.from_chain_type(
            llm=llm,
            chain_type="stuff",
            retriever=vectorstore.as_retriever()
        )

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
