from llama_index.core import VectorStoreIndex, Document
from llama_index.llms.groq import Groq
from llama_index.embeddings.ollama import OllamaEmbedding
from llama_index.core.callbacks import CallbackManager, LlamaDebugHandler
import os

# initialize debug manager and callback manager
debug_handler  =LlamaDebugHandler(print_trace_on_end=True)
callback_manager = CallbackManager([debug_handler])

llm = Groq(model="llama-3.3-70b-versatile", api_key=os.getenv("GROQ_API_KEY"))
embedding_model = OllamaEmbedding(model_name="nomic-embed-text")

# sample documents
documents = [
    Document(text="The Eiffel Tower is located in Paris, France."),
    Document(text="The Great Wall of China is a historic fortification in China."),
]

# create index with tracing enabled
index = VectorStoreIndex.from_documents(
    documents, 
    callback_manager=callback_manager,
    embed_model=embedding_model
)

query_engine = index.as_query_engine(llm=llm)

response = query_engine.query("Where is the Eiffel Tower located?")
print(response)