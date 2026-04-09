from pydantic import BaseModel, Field
from typing import List, Optional
from llama_index.readers.file import PDFReader
from llama_index.llms.groq import Groq
import json
import os

class ExperienceItem(BaseModel):
    company_name: Optional[str] = Field(description="The name of the company where the candidate worked")
    job_title: Optional[str] = Field(description="The candidate's job title at the company")
    start_date: Optional[str] = Field(description="The start date of the job")
    end_date: Optional[str] = Field(description="The end date of the job")

class EducationItem(BaseModel):
    degree: Optional[str] = Field(description="The name of the degree or certification")
    institution: Optional[str] = Field(description="The name of the university or school")
    graduation_year: Optional[str] = Field(description="The year the candidate completed their degree")

class ResumeData(BaseModel):
    name: str = Field(description="The full name of the candidate")
    email: str = Field(description="The candidate's email address")
    phone: str = Field(description="The candidate's phone number")
    education: List[EducationItem] = Field(description="A list of the candidate's education history")
    experience: List[ExperienceItem]= Field(description="A list of the candidate's work experiences")
    skills: List[str] = Field(description="A list of the candidate's technical or professional skills")

pdf_reader = PDFReader()
documents = pdf_reader.load_data('resume.pdf')
text = documents[0].text

llm = Groq(model="llama-3.3-70b-versatile", 
           api_key=os.getenv("GROQ_API_KEY")
           )

sllm = llm.as_structured_llm(ResumeData, strict=False)
response = sllm.complete(text)

resume_json = json.loads(response.text)
print(resume_json)