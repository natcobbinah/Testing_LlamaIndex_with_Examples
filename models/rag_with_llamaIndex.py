from llama_index.core import VectorStoreIndex, SimpleDirectoryReader
from llama_index.embeddings.ollama import OllamaEmbedding

# load documents from a directory
documents = SimpleDirectoryReader(input_dir="C:\\Users\\natco\\Desktop\\sample_progs\\llamaIndex\\models\\Job_Roadmap.pdf").load_data()

# define the embedding model
embedding_model = OllamaEmbedding(model_name="nomic-embed-text")

# create an index using the embedding model
index = VectorStoreIndex.from_documents(documents, embedding_model=embedding_model)
index.storage_context.persist()

# retrieving relevant chunks
retriever = index.as_retriever(similarity_top_k=2)
retrieved_nodes = retriever.retrieve("list the desired steps to achieve the job roadmap described")

for i, node_with_score in enumerate(retrieved_nodes, start=1):
    print(f"result {i}")
    print(f"score {node_with_score.score}")
    print(f"result {node_with_score.node.get_content()}")
    print("-----"*50)