import os
import re
import requests
import random

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Cookie, Response
from langchain.tools import tool
from langchain.agents import AgentExecutor, create_tool_calling_agent
from langchain_community.tools.tavily_search import TavilySearchResults
from langchain_core.messages import HumanMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from langchain.pydantic_v1 import BaseModel 
from langchain.schema import Document
from pydantic import BaseModel
from typing import List
from vector_store import get_vector_store


# # Load environment variables from the .env file
# load_dotenv('.env')

os.environ['TAVILY_API_KEY'] = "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"
os.environ["OPENAI_API_KEY"] = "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"

# Load the vector store
vector_store = get_vector_store()

# Define a mapping of relevant calculator pages for different types of calculations
calculator_pages = {
    "hra": {
        "https://api.example.com": "https://api.example.com/calculator/hra-exemption",
        "https://api.example.com": "https://api.example.com/paytax/HraCalculator"
    },
    "nps": {
        "https://api.example.com": "https://api.example.com/calculator/nps",
        "https://api.example.com": "https://api.example.com/s/nps-calculator"
    },
    "income tax": {
        "https://api.example.com": "https://api.example.com/calculator/old-vs-new",
        "https://api.example.com": "https://api.example.com/paytax/TaxCalculator",
        "https://api.example.com": "https://api.example.com/TaxCalc/income_taxcalc.aspx"
    },
    "capital gains": {
        "https://api.example.com": "https://api.example.com/s/ltcg-calculator"
    },
    "fd": {
        "https://api.example.com": "https://api.example.com/s/fd-calculator",
    },
    "mutual funds": {
        "https://api.example.com": "https://api.example.com/calculator/portfolio-review",
        "https://api.example.com": "https://api.example.com/s/mutual-fund-calculator"
    },
    "sip": {
        "https://api.example.com": "https://api.example.com/calculator/increasing-contribution",
        "https://api.example.com": "https://api.example.com/s/sip-calculator"
    },
    "retirement corpus": {
        "https://api.example.com": "https://api.example.com/calculator/retirement-corpus",
    }
}

# Function to determine the calculation type based on the query
def determine_calculation_type(query):
    query = query.lower()
    
    if "hra" in query:
        return "hra"
    elif "income tax" in query or "calculate tax" in query:
        return "income tax"
    # elif "income tax calculator" in query or "tax calculator" in query:
    #     return "income tax calculator"
    elif "capital gains" in query or "capital gain" in query:
        return "capital gains"
    elif "nps" in query:
        return "nps"
    elif "fd" in query or "fixed deposit" in query:
        return "fd"
    elif "sip" in query:
        return "sip"
    elif "retirement corpus" in query:
        return "retirement corpus"
    elif "mutual fund" in query or "mutual fund portfolio" in query:
        return "mutual funds"
    
    return None

# Choose the LLM that will drive the agents, with streaming enabled
llm = ChatOpenAI(
    openai_api_base="https://api.openai.com/v1",
    openai_api_key=os.environ['OPENAI_API_KEY'],
    model_name="gpt-4o-mini",
    temperature=0.5,
    streaming=True  # Enable streaming
)

# Initialize a global context list
context_history = []

# Initialize a dictionary to store context for each session
session_contexts = {}

def get_user_context(session_id):
    if session_id not in session_contexts:
        session_contexts[session_id] = []
    return session_contexts[session_id]

def update_context(session_id, new_interaction):
    """Add a new interaction to the context history of a specific session and maintain the size limit."""
    if session_id not in session_contexts:
        session_contexts[session_id] = []
    session_contexts[session_id].append(new_interaction)
    # Keep only the last 5 interactions (10 items for questions and answers)
    if len(session_contexts[session_id]) > 10:
        session_contexts[session_id].pop(0)


# Create the prompt template for the Informative Agent
informative_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are an expert assistant specializing in Indian tax information."
            "Your goal is to efficiently provide accurate and clear tax-related information using rag tools and web search tools. Your responses should be simple, easy to understand, and helpful for laypeople."
            "In case the user provides just keywords or does a spelling mistake, try to understand what the query was then try to relate it with tax and give information."
            "Always provide at least 3 useful links related to query."
            "Just before providing links, mention the following follow up line only : 'Refer the following links :', Stricly do not include any line starting with 'For more details'."
            "Continue asking the user questions until they provide all the necessary details required to address their query and perform the requested calculations and do not assume values for user."
            "If the user's question is a follow-up question then answer else if its not tax-related, politely inform them that you only provide assistance on tax-related matters as you are a Tax Chatbot."
        ),
        ("placeholder", "{messages}"),
        ("placeholder", "{agent_scratchpad}"),
    ]
)

# Initialize the tools
#Search Tool
search_tool = TavilySearchResults(max_results=5)

# Rag tool
@tool
def rag_tool(query: str, k: int = 3) -> List[Document]:
    """RAG Tool"""
    return vector_store.similarity_search(query, k=k)

# Function to check if a URL is valid, relevant, and specific to the query
def validate_and_extract_specific_link(url):
    try:
        # Check if the URL is accessible
        response = requests.get(url)
        if response.status_code == 200:
            return url  # Return just the URL
        return None
    except requests.RequestException:
        return None

def remove_links_and_statements(bot_message):
    # Split the message into lines
    lines = bot_message.split('\n')
    cleaned_lines = []
    removing_section = False  # Flag to track when to skip lines

    for line in lines:
        # Normalize the line by stripping leading and trailing whitespaces for better comparison
        normalized_line = line.strip()

        # Use regular expressions to detect and skip any URLs
        if re.search(r'http[s]?://', normalized_line):
            continue  # Skip lines containing URLs

        # Directly continue if the line explicitly to be removed is found
        # We use regex to ignore cases and whitespace variations
        if re.match(r'^\s*refer the following links\s*:\s*$', normalized_line, re.I):
            removing_section = True  # Start removing this section
            continue  # Skip this line completely

        # If removing section is flagged, skip until an empty or non-link line
        if removing_section:
            if not normalized_line:  # Stop skipping when an empty line is found
                removing_section = False
            continue

        # If not in the section to be removed, add the line to cleaned_lines
        if not removing_section:
            cleaned_lines.append(line)  # Add the original line to preserve formatting

    # Reconstruct the message without the removed sections
    cleaned_message = '\n'.join(cleaned_lines)
    return cleaned_message
    
# Initialize FastAPI
app = FastAPI()

# Request body model
class QueryRequest(BaseModel):
    query: str
    
@app.post("/acmetax_v1")
async def handle_query(request: QueryRequest, response: Response, session_id: str = Cookie(None)):
    # Assign a new session ID if one isn't provided
    if not session_id:
        session_id = str(random.randint(100000, 999999))  # Generate a simple session ID
        response.set_cookie(key="session_id", value=session_id)

    query = request.query
    if not query:
        raise HTTPException(status_code=400, detail="Query cannot be empty")
    
    # Update context before making the query
    update_context(session_id, f"User: {query}")  # Corrected

    # Format the context and current query into a single prompt
    current_context = get_user_context(session_id)
    context_and_query = " ".join(current_context) + f" User: {query}"
    
    # Create the agents
    informative_agent = create_tool_calling_agent(llm=llm, tools=[search_tool, rag_tool], prompt=informative_prompt) 
    # Create the agent executors with streaming enabled
    informative_agent_executor = AgentExecutor(agent=informative_agent, tools=[search_tool, rag_tool], verbose=True) 
        
    # First, use the Informative Agent to get a response with links
    response = informative_agent_executor.invoke({"messages": [HumanMessage(content=context_and_query)]}) 
    
    # Extract the model's output
    bot_message = response.get('output')
    if bot_message:
        update_context(session_id, f"Assistant: {bot_message}")  # Corrected
    #print("Assitance :", bot_message)
    
    # Extract the response content
    # bot_message = response.get('output')
    
    # Determine the type of calculation being requested
    calculation_type = determine_calculation_type(query)
    # Collect and validate links from both mandatory and other relevant sites
    validated_links = []

    if calculation_type:
        # Add links from the predefined calculator_pages dictionary
        for base_url, specific_url in calculator_pages[calculation_type].items():
            if specific_url:
                specific_link = validate_and_extract_specific_link(specific_url)
                if specific_link:
                    validated_links.append(specific_link)

    additional_links = []
    # Extract any additional links found in the initial bot response
    for word in bot_message.split():
        if "http" in word:
            url_start = word.find('](') + 2
            url_end = word.find(')', url_start)

            # Get the URL
            url = word[url_start:url_end]
            additional_link = validate_and_extract_specific_link(url)
            if additional_link:
                additional_links.append(additional_link)

    # Combine all links, making sure not to duplicate
    combined_links = list(set(validated_links + additional_links))
    # Shuffle the links to avoid a fixed order
    if combined_links:
        random.shuffle(combined_links)
        final_output = []
        links_inserted = False
        for line in bot_message.split('\n'):
            if line.startswith("- [") and not links_inserted:
                # Add just the links without any additional formatting
                final_output.extend(f"- {link}" for link in combined_links)
                links_inserted = True
            elif not line.startswith(""):
                final_output.append(line)

        # If links were not inserted (in case there were no initial placeholders), add them at the end
        if not links_inserted:
            final_output.extend(f"- {link}" for link in combined_links)
        urlString = '\n'.join(combined_links)
    else:
        urlString = None  # If no links were found, set urlString to None

    cleaned_message = remove_links_and_statements(bot_message)
        
    print("Response:\n" + cleaned_message)
        
    return {"response": cleaned_message, "url": urlString, "session_id": session_id}
