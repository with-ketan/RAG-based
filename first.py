import streamlit as st
import ollama
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.vectorstores import Chroma
from langchain.schema.runnable import RunnablePassthrough
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain.chains import create_retrieval_chain
from langchain.embeddings.base import Embeddings
from langchain_community.llms import Ollama
from langchain.prompts import ChatPromptTemplate

# Streamlit App Title
st.title("🔍 RAG Application built on LLaMA Model")

# ✅ Custom Ollama Embedding Wrapper
class OllamaEmbeddings(Embeddings):
    def __init__(self, model="llama3.2:1b"):
        self.model = model

    def embed_documents(self, texts):
        return [self._get_embedding(text) for text in texts]

    def embed_query(self, text):
        return self._get_embedding(text)

    def _get_embedding(self, text):
        response = ollama.embeddings(model=self.model, prompt=text)
        return response["embedding"]

# ✅ Load PDF and Process Data
loader = PyPDFLoader("Resume-ketan.pdf")
data = loader.load()

# ✅ Split into Chunks
text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
docs = text_splitter.split_documents(data)

# ✅ Create Chroma Vectorstore with Ollama Embeddings
vectorstore = Chroma.from_documents(docs, embedding=OllamaEmbeddings(), persist_directory="./chroma_db")

# ✅ Create Retriever
retriever = vectorstore.as_retriever(search_type="similarity", search_kwargs={"k": 10})

# ✅ Initialize Ollama LLM
llm = Ollama(model="llama3.2:1b")

# ✅ Define System Prompt
system_prompt = (
    "You are an assistant for question-answering tasks. "
    "Use the following retrieved context to answer the question. "
    "If you don't know, say you don't know. Keep it concise."
    "\n\n"
    "{context}"
)

# ✅ Define Prompt Template
prompt = ChatPromptTemplate.from_messages([
    ("system", system_prompt),
    ("human", "{input}"),
])

# ✅ Streamlit Chat Input
query = st.chat_input("Ask a question...")

if query:
    # ✅ Create RAG Chain
    question_answer_chain = create_stuff_documents_chain(llm, prompt)
    rag_chain = create_retrieval_chain(retriever, question_answer_chain)

    # ✅ Get Response
    response = rag_chain.invoke({"input": query})

    # ✅ Display Answer
    st.write(response["answer"])
