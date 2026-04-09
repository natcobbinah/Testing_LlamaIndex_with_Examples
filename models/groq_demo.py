import os

from llama_index.llms.groq import Groq

llm = Groq(model="meta-llama/Llama-4-Scout-17B-16E-Instruct", 
           api_key=os.getenv("GROQ_API_KEY")
           )

query = "What is the capital of France?"
response = llm.complete(query)
print(response)