import os
import llama_index.core
from llama_index.embeddings.ollama import OllamaEmbedding
from llama_index.core import VectorStoreIndex, Document

PHOENIX_API_KEY = (os.getenv("PHOENIX_API_KEY") or "").strip()

if PHOENIX_API_KEY:
    # Set both generic and traces-specific OTLP headers for compatibility.
    otlp_headers = f"api_key={PHOENIX_API_KEY}"
    os.environ["OTEL_EXPORTER_OTLP_HEADERS"] = otlp_headers
    os.environ["OTEL_EXPORTER_OTLP_TRACES_HEADERS"] = otlp_headers
    llama_index.core.set_global_handler(
        "arize_phoenix",
        endpoint="https://llamatrace.com/v1/traces",
    )
else:
    llama_index.core.set_global_handler("simple")
    print("PHOENIX_API_KEY missing. Using local simple trace handler.")

from llama_index.llms.groq import Groq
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
    embed_model=embedding_model
)

query_engine = index.as_query_engine(llm=llm)
response = query_engine.query("Where is the Eiffel tower located?")
print("Query completed.")
if PHOENIX_API_KEY:
    print("Trace export attempted to LlamaTrace.")
else:
    print("Tracing is using the local simple handler.")

