from llama_index.llms.openai import OpenAI
import asyncio

llm = OpenAI(
    model="gpt-4o-mini",
    api_key="some key",  # uses OPENAI_API_KEY env var by default
)

# system prompt
llm.system_prompt = "You are an AI assistant that provides concise answers based on user's query"
user_prompt = "What is the capital of France?"
response = llm.complete(user_prompt)
print(response)

# asyncio response
async def get_response():
    response = await llm.acomplete("What is the capital of France?")
    print(response.text)

asyncio.run(get_response())