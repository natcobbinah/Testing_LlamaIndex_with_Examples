import os

from llama_index.llms.groq import Groq
from llama_index.embeddings.ollama import OllamaEmbedding
from llama_index.core.memory import VectorMemory, SimpleComposableMemory, ChatMemoryBuffer
from llama_index.core.llms import ChatMessage
from llama_index.core.tools import FunctionTool
from llama_index.core.agent.workflow import FunctionAgent
import asyncio

llm = Groq(model="llama-3.3-70b-versatile", 
        api_key=os.getenv("GROQ_API_KEY")
    )

embedding_model = OllamaEmbedding(model_name="nomic-embed-text")

vector_memory = VectorMemory.from_defaults(
    vector_store=None, 
    embed_model=embedding_model,
    retriever_kwargs= {
        "similarity_top_k": 1
    }
)

chat_memory = ChatMemoryBuffer.from_defaults()

composable_memory = SimpleComposableMemory.from_defaults(
    primary_memory=chat_memory,
    secondary_memory_sources=[vector_memory]
)

messages = [
    ChatMessage.from_str("My name is Alex."),
    ChatMessage.from_str("I work at OpenAI"),
    ChatMessage.from_str("I enjoy hiking and photography"),
]

for msg in messages:
    composable_memory.put(msg)

def recall_facts(query: str) -> str:
    msgs = composable_memory.get(query)
    if not msgs:
        return "Sorry, I couldn't find anything in memory related to that"
    return "\n".join([f"{msg.role.capitalize()}: {msg.content}" for msg in msgs])

recall_tool = FunctionTool.from_defaults(
    fn=recall_facts,
    description="Retrieves stored memory context based on a query"
)

agent = FunctionAgent(
    name="MemoryAwareAssistant",
    description="An AI assistant that can recall past conversations and provide relevant responses",
    system_prompt="You are a helpful and memory-aware assistant. Use tools when necessary and referene past conversations to assist the user accurately",
    llm=llm, 
    tools=[recall_tool],
    verbose=True
)

async def interactive_chat():
    print("Welcome to your memory-aware AI assistant. Type 'exit' to quit.\n")

    while True: 
        user_input = input('You: ')
        if user_input.strip().lower() == 'exit':
            print('Goodbye!')
            break 

        # store user message in memory
        user_msg = ChatMessage(role='user', content=user_input)
        composable_memory.put(user_msg)

        # get agent response 
        try:
            response = await agent.run(user_input)
        except Exception as e:
            print('[Agent failed to call function, falling back to direct LLM response...]')
            fallback_response = await llm.acomplete(user_input)
            response = fallback_response.text 

        # store assistnat's response in memory 
        assistant_msg = ChatMessage(role="assistant", content=str(response))
        composable_memory.put(assistant_msg)

        print(f"Agent: {response}\n")

# start the chat
asyncio.run(interactive_chat())