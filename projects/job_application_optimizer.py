import json
import os
from pathlib import Path
from typing import List, Optional

import streamlit as st
from llama_index.llms.groq import Groq
from llama_index.readers.file import PDFReader
from pydantic import BaseModel, Field

st.set_page_config(page_title="Job Application Optimizer")
st.title("Job Application Optimizer")
st.markdown("Upload your resume and paste a job description to get personalized feedback")

uploaded_resume = st.file_uploader("Upload your resume (PDF)", type=["pdf"])

job_description = st.text_area("Paste the Job description")

analyze_clicked = st.button("Analyze Resume")

# data model
class ExperienceItem(BaseModel):
    company_name: str = Field(description="The name of the company where the candidate worked")
    job_title: str = Field(description="The candidate's job title at the company")
    start_date: Optional[str] = Field(description="The start date of the job")
    end_date: Optional[str] = Field(description="The end date of the job")

class EducationItem(BaseModel):
    degree: str = Field(description="The name of the degree or certification")
    institution: str = Field(description="The name of the university or school")
    graduation_year: Optional[int] = Field(description="The year the candidate completed their degree")

class ResumeData(BaseModel):
    name: str = Field(description="The full name of the candidate")
    email: str = Field(description="The candidate's email address")
    phone: str = Field(description="The candidate's phone number")
    education: List[EducationItem] = Field(description="The candidate's education history")
    experience: List[ExperienceItem] = Field(description="The candidate's work experience")
    skills: List[str] = Field(description="The candidate's technical or professioal skills")

groq_api_key = os.getenv("GROQ_API_KEY")

if analyze_clicked:
    if not uploaded_resume:
        st.warning("Please upload your resume PDF before analyzing.")
    elif not job_description.strip():
        st.warning("Please paste a job description before analyzing.")
    elif not groq_api_key:
        st.error("Missing GROQ_API_KEY. Set it in your environment, then rerun the app.")
    else:
        with st.spinner("Processing resume..."):
            try:
                temp_path = Path("temp_resume.pdf")
                temp_path.write_bytes(uploaded_resume.getbuffer())

                reader = PDFReader()
                documents = reader.load_data(str(temp_path))
                if not documents:
                    st.error("Could not read text from the uploaded resume PDF.")
                    st.stop()

                resume_text = documents[0].text
                llm = Groq(model="llama-3.3-70b-versatile", api_key=groq_api_key)
                sllm = llm.as_structured_llm(ResumeData)
                response = sllm.complete(resume_text)
                extracted_data = json.loads(response.text)

                prompt = f"""
You are a resume optimization assistant.

Here is a job description the candidate is interested in:

{job_description}

Here is the candidate's resume in structured form:
{json.dumps(extracted_data, indent=2)}

Based on this information, provide helpful, actionable suggestions to improve the resume and tailor it
more closely to the job. Focus on relevance, missing keywords, skills alignment, and formatting tips.
"""

                feedback = llm.complete(prompt)

                st.subheader("Suggestions to Improve your resume")
                st.write(feedback.text)
            except Exception as exc:
                st.exception(exc)