from crewai import Crew, Task, Agent
#import app.agents
import os
#from app.agents import information_gatherer, tax_analyst
#from app.tasks import info_gathering_task, info_verification_task
from langchain_openai import ChatOpenAI
from tools import pdf_search_tool, web_search_tool

#os.environ["OPENAI_API_KEY"] = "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" product
#os.environ["OPENAI_API_KEY"] = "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" dev
#os.environ['TAVILY_API_KEY'] = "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"

GOOGLE_CUSTOM_SEARCH_API_KEY='REDACTED'
GOOGLE_CUSTOM_SEARCH_CX='14c6e3cee0999448a'

os.environ["GOOGLE_CSE_ID"] = GOOGLE_CUSTOM_SEARCH_CX
os.environ["GOOGLE_API_KEY"] = GOOGLE_CUSTOM_SEARCH_API_KEY
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel
import uvicorn

llm = ChatOpenAI(
    openai_api_base="https://api.openai.com/v1",  # Default OpenAI API endpoint
    openai_api_key=os.environ["OPENAI_API_KEY"],  # Use OpenAI API key
    #model_name="gpt-4o-mini",  # Specify the OpenAI GPT model to use
    model_name="gpt-3.5-turbo",
    temperature=0.5,
)


# Define Agent 1: Information Gatherer
information_gatherer = Agent(
    role='Indian TAX Information Gatherer',
    goal='Gather relevant Indian tax information based on the user query using vectorstore or use web search tool.',
    backstory=(
        "Do answer irrelvent questions other than tax and finance of india"
        "You should efficiently gather tax-related information using appropriate tools. "
        "Focus on giving faster & quality response"
        "You are an Expert in routing queries to vectorstore, understanding query scope. "
        "First Use vectorstore for Retrieval Augmented Generation; otherwise, use web search tool"
        "You should question back user if you need additional information or user specific information for any tax calculation"
        "Do not assume values for user instead ask user for additional information"
    ),
    tools=[pdf_search_tool,web_search_tool], 
    verbose=True,
    llm=llm,
    allow_delegation=False,
)

# Define Agent 2: Tax Analyst
tax_analyst = Agent(
    role='Indian Tax Advisor and Planner',
    #goal='Verify the gathered information is related to tax and explain it in layman terms.',
    goal='Provide comprehensive tax advice and financial planning assistance tailored to Indian laws and regulations. Help users understand and optimize their tax obligations and overall financial health.',
    backstory=(
        "Focus on giving faster & quality response"
        "You Final reponse should be like your guiding them"
        "You are an individual who is a financial expert holding specialized tax accounting, tax law knowledge, and know-how. "
        "In complicated financial cases, the services of a tax advisor are typically retained to reduce the tax payable while staying compliant with the law."
        "You specialize in analyzing tax information and making sure it is easy for users to understand, ensuring accuracy and clarity."
    ),
    verbose=True,
    llm=llm,
    allow_delegation=False,
)




# Initialize FastAPI
app = FastAPI()

# Request body model
class QueryRequest(BaseModel):
    query: str


@app.post("/acmetax_v1")
async def handle_query(request: QueryRequest):
    query = request.query
    #query = request
    if not query:
        raise HTTPException(status_code=400, detail="Query cannot be empty")
    




    info_gathering_task = Task(
    description=(
        "Analyze {question} to determine if it is a general tax question or a tax calculation query. "
        "Return 'vectorstore' for vectorstore search or 'calculation' if it involves tax calculation. "
        "Ask user about their details which will be required for tax calculations"
    ),
    expected_output=(
        "Relevant tax information or a structured tax calculation based on Indian tax laws."
    ),
    tools=[pdf_search_tool,web_search_tool],
    agent=information_gatherer,
    async_execution=False
    )

    # Define Task 3: Information Verification Task
    info_verification_task = Task(
    description=(
        "Evaluate the response from info_gathering_task for {question}. "
        "Do not provide an answer if query is not related to finance & tax, instead say 'Sorry, I am a Tax Chatbot'"
        "Return a clear and concise answer if it resolves the question, otherwise gather information again. "
        "Explain in layman terms and provide web links if available. Perform calculations if needed."
    ),
    expected_output=(
        "Clear response if info_gathering_task resolves the question. "
        "If calculations are required, perform and share the result."
        "Also share relevant link to the user"
    ),
    tools=[pdf_search_tool,web_search_tool],
    agent=tax_analyst,
    async_execution=False
    )




    tax_advisor_crew=Crew(
    agents=[information_gatherer, tax_analyst],
    tasks=[info_gathering_task, info_verification_task],
    memory=False,
    embedder={
        "provider": "huggingface",
        "config":{
            "model": 'BAAI/bge-small-en-v1.5'
            }
        }
    #process=Process.sequential
    )
    # Run the crew and get the result
    result = tax_advisor_crew.kickoff(inputs={'question': query})
    
    # Return the result
    return {"response": result}


# Run the crew with a sample user query
#result = tax_advisor_crew.kickoff(inputs={'question': 'What is TAX ACT in 3 lines'})
#print(result)