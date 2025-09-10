from langchain_community.llms import Ollama

try:
    llm = Ollama(model="llama3.2:1b")
    response = llm("Hello, how are you?")
    print("LLM Response:", response)
except Exception as e:
    print(f"Error initializing LLM: {e}")
