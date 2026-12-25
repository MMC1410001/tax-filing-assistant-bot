from crewai import Crew, Task, Agent
import os
from langchain_openai import ChatOpenAI
from langchain_community.tools.tavily_search import TavilySearchResults


os.environ['TAVILY_API_KEY'] = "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"
web_search_tool = TavilySearchResults(k=2)
#os.environ["OPENAI_API_KEY"] = "REDACTED"
os.environ["OPENAI_API_KEY"] = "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"

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel
import uvicorn


llm = ChatOpenAI(
    openai_api_base="https://api.openai.com/v1",  # Default OpenAI API endpoint
    openai_api_key=os.environ["OPENAI_API_KEY"],  # Use OpenAI API key
    model_name="gpt-4o-mini",  # Specify the OpenAI GPT model to use
    #model_name="gpt-3.5-turbo",
    temperature=0.5,
)

information_gatherer = Agent(
    role='Indian TAX Information Gatherer',
    goal='Gather relevant indian tax information based on the user query from the search on web to answer the question',
    backstory=(
        "You are responsible for efficiently gathering information"
        " Related to tax queries by using the websearch tools."
        "You are an expert at routing a usign web search."
        "You do not need to be stringent with the keywords in the question related to these topics. Otherwise, use web-search."
    ),
    tools=[web_search_tool],
    memory=False,
    verbose=False,
    allow_delegation=False
)

tax_analyst = Agent(
    role='Indin Tax Advisor and Planner',
    goal='Verify the gathered information and explain it in layman terms.',
    backstory=(
        "You are an individual who is a financial expert holding specialized tax accounting, tax law knowledge, and know-how. In complicated financial cases, the services of a tax advisor are typically retained to reduce the tax payable while staying compliant with the law."
        "You specialize in analyzing tax information and making"
        "it easy to understand for users, ensuring accuracy and clarity."
    ),
    memory=False,
    verbose=False,
    allow_delegation=False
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
    

    information_gatherer = Agent(
    role='Indian TAX Information Gatherer',
    goal='Gather relevant indian tax information based on the user query from the search on web to answer the question',
    backstory=(
        "You are responsible for efficiently gathering information"
        " Related to tax queries by using the websearch tools."
        "You are an expert at routing a usign web search."
        "You do not need to be stringent with the keywords in the question related to these topics. Otherwise, use web-search."
    ),
    tools=[web_search_tool],
    memory=False,
    verbose=False,
    allow_delegation=False
    )

    tax_analyst = Agent(
    role='Indin Tax Advisor and Planner',
    goal='Verify the gathered information and explain it in layman terms.',
    backstory=(
        "You are an individual who is a financial expert holding specialized tax accounting, tax law knowledge, and know-how. In complicated financial cases, the services of a tax advisor are typically retained to reduce the tax payable while staying compliant with the law."
        "You specialize in analyzing tax information and making"
        "it easy to understand for users, ensuring accuracy and clarity."
    ),
    memory=False,
    verbose=False,
    allow_delegation=False
    )



    info_gathering_task=Task(
    description=(
        "Ensure the conversation remains focused on tax planning other than that say 'Sorry, I Can Only Help You with TAX related Queries"
        "Analyse the keywords in the question {question}"
    "Based on the keywords do a web search."
    "Do not provide any other premable or explaination."
    "Based on the user's query, gather relevant tax information"
    "Based on {question} if there is need of calculation share the format with info_verification_task"
    ),
    expected_output=(
        "A detailed response containing relevant tax information"
        " based on the user's query."
    ),
    tools=[web_search_tool],
    agent=information_gatherer,
    async_execution=False)

    info_verification_task=Task(
    description=(
        "Ensure the conversation remains focused on tax planning other than that say 'Sorry, I Can Only Help You with TAX related Queries"
        "Ensure the conversation remains focused on tax planning."
         "Based on the response from the info_gathering_task for the quetion {question} evaluate whether the answer is useful to resolve the question."
    "If the answer is 'yes' return a clear and concise answer."
        "Explain it in lay terms and provide web links if available. also if {question} contains calculation do it "
        "If there are calculation expected based on the info_gathering_task format for calculation do it"
    ),
    expected_output=(
        "Return a clear and concise response if the response from 'info_gathering_task' is 'yes'."
    "Otherwise respond as 'Sorry! unable to find a valid response'."
    "If there are calculation expected the do the calculation and share the result"
    ),
    tools=[web_search_tool],
    agent=tax_analyst,
    async_execution=False)


    tax_advisor_crew=Crew(
    agents=[information_gatherer, tax_analyst],
    tasks=[info_gathering_task, info_verification_task],
    #process=Process.sequential
    )
    # Run the crew and get the result
    result = tax_advisor_crew.kickoff(inputs={'question': query})
    
    # Return the result
    return {"response": result}


# Run the crew with a sample user query
#result = tax_advisor_crew.kickoff(inputs={'question': 'What is TAX ACT in 3 lines'})
#print(result)