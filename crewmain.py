from crewai import Crew, Task, Agent, Process
import os
from langchain_openai import ChatOpenAI
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel
import uvicorn
from crewai_tools import PDFSearchTool
import os
#from langchain_community.utilities import GoogleSearchAPIWrapper
#from langchain.tools.google_search import GoogleSearchAPIWrapper
#from langchain-google-community import GoogleSearchAPIWrapper
from langchain_core.tools import Tool
from langchain_community.tools.tavily_search import TavilySearchResults
from langchain_community.tools import DuckDuckGoSearchRun, DuckDuckGoSearchResults
from langchain_community.utilities import DuckDuckGoSearchAPIWrapper

#wrapper = DuckDuckGoSearchAPIWrapper(region="de-de", time="d", max_results=5)

#web_search_tool = DuckDuckGoSearchResults(api_wrapper=wrapper)

os.environ["GOOGLE_CSE_ID"] = '14c6e3cee0999448a'
os.environ["GOOGLE_API_KEY"] = 'REDACTED'

os.environ['TAVILY_API_KEY'] = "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"
web_search_tool = TavilySearchResults(k=3)

print("started running tool")
#search = GoogleSearchAPIWrapper()

#def top5_results(query):
#    return search.results(query, 7)

'''web_search_tool1= Tool(
    name="Scrape Google Searches",
    #description="Detail Search Google and return top 7 results with links.",
    description="Do Detail Google search and provide whole website content with relevant links ",
    func=search.run,
    #func=top5_results
    k=5
)'''




llm = ChatOpenAI(
    openai_api_base="https://api.openai.com/v1",  # Default OpenAI API endpoint
    openai_api_key=os.environ["OPENAI_API_KEY"],  # Use OpenAI API key
    model_name="gpt-4o-mini",  # Specify the OpenAI GPT model to use
    #model_name="gpt-3.5-turbo",
    temperature=0.5,
)


researcher = Agent(
  role='Information Collector',
  goal='Gather relevant and accurate information from various websearch to assist in tax planning.',
  backstory=(
    "As an experienced researcher, you excel at finding the most accurate and up-to-date information related to TAX and Finance"
    "You are an expert at doing web search."
    "Your skills in using various tools and web search ensure that you provide the best data for tax planning based on latest assesment year"
    "Use websearch"
  ),
    #tools=[pdf_search_tool, web_search_tool],
    tools=[web_search_tool],
    llm=llm,
    #memory=True,
    verbose=True,
    allow_delegation=False
)

tax_advisor_planner = Agent(
  role='Indian Tax Advisor and Planner',
  goal='Provide comprehensive tax planning solutions and advice to users.',
  backstory=(
    "Your expertise helps users optimize their tax savings and comply with regulations."
    "With extensive knowledge of Indian tax laws and financial planning, you guide users in making informed decisions."
    
  ),
    #tools=[pdf_search_tool, web_search_tool],
    #tools=[web_search_tool],
    #memory=True,
    llm=llm,
    verbose=True,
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
    

    information_collection_task = Task(
    description=(
        "Ensure the conversation remains focused on tax planning."
        "Based on the response from the info_gathering_task for the quetion {question} evaluate whether the answer is useful to resolve the question."
        "Collect all necessary information regarding the user's query on tax planning."
        "Use available tools to gather data from various sources such as PDFs and web search"
        "If required perform Google searches to get the required formulas for tax calculation and provide relevant website links."
        
    ),
    expected_output=("Relevant tax information or a structured tax calculation based on Indian tax laws."
                     ),
    #tools=[pdf_search_tool, web_search_tool],
    tools=[web_search_tool],
    agent=researcher
    )
    

    tax_planning_task = Task(
    description=(
    "Ensure the conversation remains focused on tax planning."
    "Provide tax planning advice based on the collected information."
    "Based on the response from the info_gathering_task for the quetion {question} evaluate whether the answer is useful to resolve the question."
    "Calculate the user's tax based on the given salary and suggest tax-saving strategies by default pick latest assesment year"
    "If there are calculation expected based on the info_gathering_task format for calculation do it"
    #"If the provided information is incomplete, request additional details using a template."
    "Perform Google searches to get the required formulas for tax calculation and provide relevant website links."
    ),
    expected_output=('A detailed tax planning including tax calculations, tax-saving strategies, for latest assesment year and any follow-up questions if necessary.'
                     ),
    tools=[web_search_tool],
    agent=tax_advisor_planner
    )



    print("started crew")
    tax_advisor_crew=Crew(
    agents=[researcher, tax_advisor_planner],
    tasks=[information_collection_task, tax_planning_task],
    
    process=Process.sequential
    )
    # Run the crew and get the result
    result = tax_advisor_crew.kickoff(inputs={'question': query})
    
    # Return the result
    return {"response": result}


# Run the crew with a sample user query
#result = tax_advisor_crew.kickoff(inputs={'question': 'What is TAX ACT in 3 lines'})
#print(result)