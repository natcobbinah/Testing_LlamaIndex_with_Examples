import os

from llama_index.llms.groq import Groq
from llama_index.core.agent.workflow import FunctionAgent, AgentWorkflow
from llama_index.core.tools import FunctionTool
import random
import asyncio

llm = Groq(model="llama-3.3-70b-versatile", 
           api_key=os.getenv("GROQ_API_KEY")
           )

# tool - check order status
def fetch_order_status(order_id: str) -> str:
    print("Fetching order status for order ID:", order_id)
    status = random.choice(['Shipped', 'in transit', 'delivered', "Out for Delivery", "Cancelled"])
    return f"Order {order_id} is currently {status}"

# tool - process return requests
def process_return(item_id: str) -> str: 
    print("Processing return request")
    return f"Return request for item {item_id} has been initiated successfully"

# tool - search products
def search_products(price:int) -> list: 
    print("Searching for products")
    print("Price", price)
    sample_products = [
        {"name": "Galaxy Fit 2", "price": 99},
        {"name": "Samsung watch", "price": 199},
        {"name": "Fitbit Inspire", "price": 89},
        {"name": "Mi Band 6", "price": 45},
    ]

    filtered_product_list = [p for p in sample_products if p["price"] <= price]
    print("Filtered product list", filtered_product_list)
    return filtered_product_list


def summarize_reviews(product_name:str) -> str: 
    print("Summarizing reviews for product", product_name)
    reviews = {
        "Galaxy Fit 2": [
            "Great battery life!",
            "Very lightweight and comfortable.",
            "Lacks some features of premium models."
        ],
        "Samsung Galaxy Watch 4": [
            "Excellent display and fast performance.",
            "Battery drains quickly.",
            "Great fitness tracking features."
        ]
    }

    product_reviews = reviews.get(product_name, ["No reviews found."])
    summary = f"Summary for {product_name}:" + " ".join(product_reviews)
    return "Summary of the product reviews " + summary

# planner tool logic
def planner_logic(query: str) -> dict:
    print("Planner logic called")
    tasks = []
    if "return" in query.lower():
        tasks.append("Return order task")
        print("Return order task true")
    if "status" in query.lower():
        tasks.append("Fetch order status task")
        print("Fetch order status task true")
    if "find" in query.lower() or "search" in query.lower():
        tasks.append("Search product task")
        print("Search product task true")
    if "summarize" in query.lower() or "summary" in query.lower():
        tasks.append("Summarize product reviews task")
        print("Summarize product true")
    return "List of tasks to be done using relevant agents: " + tasks


fetch_order_status_tool = FunctionTool.from_defaults(fn=fetch_order_status)
process_return_tool = FunctionTool.from_defaults(fn=process_return)
search_products_tool = FunctionTool.from_defaults(fn=search_products)
summarize_reviews_tool = FunctionTool.from_defaults(fn=summarize_reviews)
planner_tool = FunctionTool.from_defaults(fn=planner_logic)

order_agent = FunctionAgent(
    llm=llm, 
    tools=[fetch_order_status_tool, process_return_tool],
    name="OrderSupportAgent",
    description="Handles order status checks and return requests",
    system_prompt="You are an expert in order support. Answer only order-related queries"
)

product_agent = FunctionAgent(
    llm=llm, 
    tools=[search_products_tool],
    name="ProductExpertAgent",
    description="Finds products based on categry and budget",
    system_prompt="You are a product recommendation expert. Answer only product search queries"
)

summarizer_agent = FunctionAgent(
    llm=llm, 
    tools=[summarize_reviews_tool],
    name="SummarizerAgent",
    description="Summarizes user reviews for a given product",
    system_prompt="You are an expert in summarizing product reviews. Summarize clearly and concisely"
)

planner_agent = FunctionAgent(
    llm=llm, 
    tools=[planner_tool],
    name="PlannerAgent",
    description="Analyzes the user query and splits it into subtasks that can be assigned to the available specialized agents.",
    system_prompt="You are a planning agent that analyzes complex user queries and divides them into actionable tasks to be handled by relaevant agents."
)

agent_workflow = AgentWorkflow(
    agents = [planner_agent, order_agent, product_agent, summarizer_agent],
    root_agent=planner_agent.name,
)

async def run_query():
    query = "I want to know the status of my order with ID h45 and return my Galaxy Fit 2"

    response = await agent_workflow.run(user_msg=query)

    print("\nResponse:\n", response)


asyncio.run(run_query())