from crewai_tools import PDFSearchTool
#from langchain_community.tools.tavily_search import TavilySearchResults
import os
from langchain.utilities import GoogleSearchAPIWrapper
#from langchain-google-community import GoogleSearchAPIWrapper
from langchain_core.tools import Tool

GOOGLE_CUSTOM_SEARCH_API_KEY='REDACTED'
GOOGLE_CUSTOM_SEARCH_CX='14c6e3cee0999448a'

os.environ["GOOGLE_CSE_ID"] = GOOGLE_CUSTOM_SEARCH_CX
os.environ["GOOGLE_API_KEY"] = GOOGLE_CUSTOM_SEARCH_API_KEY

#os.environ['GOOGLE_CUSTOM_SEARCH_CX'] = os.getenv('GOOGLE_CUSTOM_SEARCH_CX')
#os.environ['GOOGLE_CUSTOM_SEARCH_API_KEY'] = os.getenv('GOOGLE_CUSTOM_SEARCH_API_KEY')
print("started running tool")
search = GoogleSearchAPIWrapper()

def top5_results(query):
    return search.results(query, 7)

web_search_tool = Tool(
    name="Scrape google searches",
    #description="Detail Search Google and return top 7 results with links.",
    description="useful for when you need to ask the agent to search the internet",
    func=search.run,
    #func=top5_results
    k=9
)



#tool for RAG
print("started rag tool")
pdf_search_tool = PDFSearchTool(pdf='IT_act.pdf',
    config=dict(
        llm=dict(
            #provider="groq", # or google, openai, anthropic, llama2, ...
            config=dict(
                model="gpt-3.5-turbo",
                # temperature=0.5,
                # top_p=1,
                # stream=true,
            ),
        ),
        embedder=dict(
            provider="huggingface", # or openai, ollama, ...
            config=dict(
                model="BAAI/bge-small-en-v1.5",
                #task_type="retrieval_document",
                # title="Embeddings",
            ),
        ),
    )
)
print("rag end")

#os.environ['TAVILY_API_KEY'] = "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"
#web_search_tool = TavilySearchResults(k=3)