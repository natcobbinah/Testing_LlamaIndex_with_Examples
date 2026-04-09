from llama_index.core.schema import TextNode
from llama_index.embeddings.ollama import OllamaEmbedding
from llama_index.core import VectorStoreIndex
from llama_index.core.evaluation import RetrieverEvaluator

# Define knowledge nodes (geographic landmarks) with custom IDs
node1 = TextNode(text="Mount Everest is the tallest mountain in the world, at 8848 meters.", id_="mount-everest")
node2 = TextNode(text="K2 is the second-tallest mountain in the world, at 8611 meters.", id_="k2-mountain")
node3 = TextNode(text="The Nile is the longest river in the world, stretching about 6,650 km.", id_="nile-river")
node4 = TextNode(text="The Amazon River is the second longest river, at approximately 6,400 km.", id_="amazon-river")

nodes = [node1, node2, node3, node4]

embedding_model = OllamaEmbedding(model_name="nomic-embed-text")

index = VectorStoreIndex(nodes, embed_model=embedding_model)

retriever = index.as_retriever(similarity_top_k=2)

retriever_evaluator = RetrieverEvaluator.from_metric_names(
    ["hit_rate", "mrr"], retriever=retriever
)

query_text = "Which is the tallest mountain in the world?"
expected_nodes = ["mount-everest"]

eval_result = retriever_evaluator.evaluate(query_text, expected_nodes)
print(eval_result)