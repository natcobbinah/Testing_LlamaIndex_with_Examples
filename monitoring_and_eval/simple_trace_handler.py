import llama_index.core
from llama_index.core import VectorStoreIndex, Document
from llama_index.llms.groq import Groq
from llama_index.embeddings.ollama import OllamaEmbedding
import os

# Enable basic debugging
llama_index.core.set_global_handler("simple")

llm = Groq(model="llama-3.3-70b-versatile", api_key=os.getenv("GROQ_API_KEY"))
embedding_model = OllamaEmbedding(model_name="nomic-embed-text")

# Creating sample documents
documents = [
    Document(text="The Eiffel Tower is located in Paris, France."),
    Document(text="The Great Wall of China is a historic fortification in China."),
]

# Indexing documents and enabling query execution
index = VectorStoreIndex.from_documents(documents, embed_model=embedding_model)
query_engine = index.as_query_engine(llm=llm)
response = query_engine.query("Where is the Eiffel Tower located?")