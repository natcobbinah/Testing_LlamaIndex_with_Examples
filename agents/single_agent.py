import os

from llama_index.llms.groq import Groq
from llama_index.core.agent.workflow import FunctionAgent
from llama_index.core.tools import FunctionTool
import random
import asyncio

llm = Groq(model="llama-3.3-70b-versatile", 
           api_key=os.getenv("GROQ_API_KEY")
           )

def get_order_status(order_id: str) -> str:
    status = random.choice(['shipped', 'in transit', 'delivered', 'processing'])
    return f"Order {order_id} is currently {status}"

def process_return(item_id: str) -> str: 
    return f"Return request for itme {item_id} has been initiated"

def search_products(category: str, max_price: float) -> str: 
    sample_products = {
        "laptop": ["Laptop A - $900", "Laptop B - $850", "Laptop  C - $999"],
        "phone": ["Phone X - $700", "Phone Y - $650", "Phone  Z - $800"]
    }
    products = sample_products.get(category.lower(), [])
    filtered_products = [p for p in products if float(p.split("$")[-1]) <= max_price]
    return f"Found products: {','.join(filtered_products)}" if filtered_products else "No products found"

order_status_tool = FunctionTool.from_defaults(fn=get_order_status)
return_tool = FunctionTool.from_defaults(fn=process_return)
search_tool = FunctionTool.from_defaults(fn=search_products)

agent = FunctionAgent(
    name="CustomerSupportAgent",
    description="An AI assistnat for handling customer support queries",
    system_prompt="Youa are a helpful assistant that can check order status, process returns, and search for products" \
    ". When searching, extract the product category and price from the query and call the appropriate tool",
    llm = llm, 
    tools =[order_status_tool, return_tool, search_tool]
)

queries = [
    "Where’s my order? Order ID: 12345",
    "Can I return this item? Item ID: ABC987",
    "Find me a laptop under $1,000."
]

async def run_agent():
    for query in queries: 
        response = await agent.run(user_msg=query)
        print(f"User: {query}\n Agent: {response}\n")

asyncio.run(run_agent())