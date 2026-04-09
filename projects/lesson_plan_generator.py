import asyncio
import os

import llama_index.core
import streamlit as st
from llama_index.core.workflow import Event, StartEvent, StopEvent, Workflow, step
from llama_index.llms.groq import Groq

llama_index.core.set_global_handler("simple")

class LearningObjectivesEvent(Event):
    objectives: str 

class OutlineEvent(Event):
    objectives: str 
    outline: str

class ActivitySuggestionsEvent(Event):
    objectives: str 
    outline: str
    activities: str

class LessonPlanWorkflow(Workflow):
    llm = Groq(model="llama-3.3-70b-versatile", api_key=os.getenv("GROQ_API_KEY"))

    def __post_init__(self):
        self.add_step(self.generate_objectives, StartEvent)
        self.add_step(self.generate_outline, LearningObjectivesEvent)
        self.add_step(self.suggest_activities, OutlineEvent)
        self.add_step(self.generate_lesson_plan, ActivitySuggestionsEvent)

    @step
    async def generate_objectives(self, event: StartEvent) -> LearningObjectivesEvent:
        prompt = f"""
        You are an experienced teacher. Based on the following lesson topic, write 2-3 clear and measurable learning objectives.

        Topic: {event.input}
        """

        response = await self.llm.acomplete(prompt)
        return LearningObjectivesEvent(objectives=response.text)
    
    @step
    async def generate_outline(self, event: LearningObjectivesEvent) -> OutlineEvent:
        prompt = f"""
        You're designing a lesson plan. Based on the followng learning objectives, create a short 
        instructional outline that includes an introduction, two main activities, and a conclusion.

        Learning objectives:
        {event.objectives}

        Respond with a clear and structured outline
        """
        response = await self.llm.acomplete(prompt)
        return OutlineEvent(objectives=event.objectives, outline=response.text)
    
    @step
    async def suggest_activities(self, event: OutlineEvent) -> ActivitySuggestionsEvent:
        prompt = f"""
        You're a lesson planning assistant. Based on the following instructional outline and learning objectives
        suggest 2-3 creative and age-appropriate learning objectives.

        Learning Objectives:
        {event.objectives}

        Instructional Outline:
        {event.outline}

        Respond with a list of activity suggestions and brief descriptions for each
        """

        response = await self.llm.acomplete(prompt)
        return ActivitySuggestionsEvent(
            objectives=event.objectives, 
            outline=event.outline, 
            activities=response.text
        )
    

    @step
    async def generate_lesson_plan(self, event: ActivitySuggestionsEvent) -> StopEvent:
        prompt = f"""
        You're generating a classroom-ready lesson plan using the following components:

        Learning objectives:
        {event.objectives}

        Instructional Outline:
        {event.outline}

        Suggested Activities 
        {event.activities}

        Write a complete, well-structured lesson plan that a teacher can use. Include headings
        , formatting, and make the language clear and supportive.
        """
        response = await self.llm.acomplete(prompt)
        return StopEvent(result=response.text)

async def build_lesson_plan(topic_input: str) -> str:
    workflow = LessonPlanWorkflow()
    result = await workflow.run(input=topic_input)
    return result


def run_lesson_plan(topic_input: str) -> str:
    try:
        return asyncio.run(build_lesson_plan(topic_input))
    except RuntimeError:
        loop = asyncio.new_event_loop()
        try:
            return loop.run_until_complete(build_lesson_plan(topic_input))
        finally:
            loop.close()


st.set_page_config(page_title="Lesson Plan Generator")
st.title("Lesson Plan Generator")
st.markdown("Type a lesson topic and click the button to generate a full lesson plan.")

topic_input = st.text_input(
    "Lesson topic",
    placeholder="Example: Introduction to plant life cycles",
)

grade_level = st.text_input(
    "Grade level (optional)",
    placeholder="Example: Grade 5",
)

lesson_duration = st.text_input(
    "Lesson duration (optional)",
    placeholder="Example: 45 minutes",
)

generate_clicked = st.button("Generate Lesson Plan")

if generate_clicked:
    if not topic_input.strip():
        st.warning("Please enter a lesson topic before generating.")
    else:
        context_parts = [f"Topic: {topic_input.strip()}"]
        if grade_level.strip():
            context_parts.append(f"Grade level: {grade_level.strip()}")
        if lesson_duration.strip():
            context_parts.append(f"Lesson duration: {lesson_duration.strip()}")

        workflow_input = "\n".join(context_parts)

        with st.spinner("Generating lesson plan..."):
            try:
                lesson_plan = run_lesson_plan(workflow_input)
                st.subheader("Generated Lesson Plan")
                st.write(lesson_plan)
            except Exception as exc:
                st.exception(exc)
