import os
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import HumanMessage
from langchain.agents import AgentExecutor, create_tool_calling_agent
from langchain_community.tools.tavily_search import TavilySearchResults
from langchain_openai import ChatOpenAI
#from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel

# Load environment variables from the .env file
#load_dotenv('.env')


os.environ['TAVILY_API_KEY'] = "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"
os.environ["OPENAI_API_KEY"] = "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"
# Set up API key from environment variable
#os.environ['1F_GPT_KEY'] = os.getenv('1F_GPT_KEY')

# Initialize the tools
tools = [TavilySearchResults(max_results=2)]
#web_search_tool = TavilySearchResults(k=2)


# Choose the LLM that will drive the agent
llm = ChatOpenAI(openai_api_base="https://api.openai.com/v1", 
                  openai_api_key=os.environ['OPENAI_API_KEY'], 
                  model_name="gpt-4o-mini", 
                  temperature=0.5)

# Create the prompt template for the agent
prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a helpful assistant specializing in Indian Tax and Finance information and calculations. "
            "You efficiently gather relevant tax information using web search tools and provide clear explanations in layman terms. "
            "You should ask the user for additional information if needed for tax calculations, and never assume values. Also if asked for additional information then add 'cross_question=True else False'"
            "For non-tax related queries, politely inform the user that you are a Sorry, I Can Only Help You With TAX Related Queries"
        ),
        ("placeholder", "{messages}"),
        ("placeholder", "{agent_scratchpad}"),
    ]
    )





# Initialize FastAPI
app = FastAPI()

# Request body model
class QueryRequest(BaseModel):
    query: str


@app.post("/acmetax_v2")
async def handle_query(request: QueryRequest):
    query = request.query
    #query = request
    if not query:
        raise HTTPException(status_code=400, detail="Query cannot be empty")
    
    
    # Create the tool calling agent
    agent = create_tool_calling_agent(llm, tools, prompt)
    # Create the agent executor
    agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True)
    response = agent_executor.invoke({"messages": [HumanMessage(content=query)]})
    # Extract the response content
    bot_message = response.get('output')
    return {"response": bot_message}



# Interactive loop
#print("Type 'quit' to exit.")
"""while True:
    user_input = input("\nYou: ")
    if user_input.lower() == 'quit':
        break
    
    response = agent_executor.invoke({"messages": [HumanMessage(content=user_input)]})

    # Extract the response content
    bot_message = response.get('output')

    print(f"\nBot: {bot_message}")

print("\nGoodbye!\n")"""