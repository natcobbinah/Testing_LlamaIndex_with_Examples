from llama_index.core.workflow import Event 
from llama_index.llms.groq import Groq
from llama_index.core.workflow import step, StartEvent, StopEvent, Workflow
import asyncio
from llama_index.utils.workflow import draw_all_possible_flows
import os

class FunFactEvent(Event):
    fact: str

class FunFactWorkflow(Workflow):
    llm = Groq(model="llama-3.3-70b-versatile", 
        api_key=os.getenv("GROQ_API_KEY")
    )

    def __post_init__(self):
        self.add_step(self.generate_fact, StartEvent)
        self.critique_step(self.critique_fact, FunFactEvent)

    @step
    async def generate_fact(self, event: StartEvent) -> FunFactEvent:
        response = await self.llm.acomplete("Tell me an interesting fun fact")
        fact = response.text # extract text from completionResponse
        return FunFactEvent(fact=fact)
    
    @step
    async def critique_fact(self, event: FunFactEvent) -> StopEvent:
        response = await self.llm.acomplete(f"Critique this fact: {event.fact}")
        critique = response.text # extract text from completionResponse
        return StopEvent(result=critique)
    
async def  main():
    workflow = FunFactWorkflow()
    result = await workflow.run() # ensure proper async execution

    print(result)
    draw_all_possible_flows(workflow)


asyncio.run(main())

