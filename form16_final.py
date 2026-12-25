import os
import shutil
from dotenv import load_dotenv
from langchain.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores.chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_openai import ChatOpenAI
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain.chains import create_retrieval_chain
from langchain.prompts import PromptTemplate
import tempfile
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse
import uuid

#load_dotenv()
OPENAI_API_KEY= 'REDACTED'

# Initialize FastAPI
app = FastAPI()

# PDF processing function
def process_pdf(pdf_path: str):
    # Define the directory for the vector store
    persist_directory = "vector_db_" + str(uuid.uuid4())  # Use a unique directory for each process

    # Remove the old database if it exists
    if os.path.exists(persist_directory):
        shutil.rmtree(persist_directory)

    # Load the PDF document using PyPDFLoader
    loader = PyPDFLoader(pdf_path)
    pages = loader.load()

    # Split the document into chunks
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=250,
        chunk_overlap=50
    )
    chunks = splitter.split_documents(pages)

    # Load the HuggingFace embeddings
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

    # Create a Chroma vector store
    vectorstore = Chroma.from_documents(chunks, embeddings, persist_directory=persist_directory)

    # Create a retriever from the vector store
    retriever = vectorstore.as_retriever(search_kwargs={"k": 5})

    # Initialize the LLM (OpenAI model)
    llm = ChatOpenAI(
        model="gpt-4o-mini",
        temperature=0.5,
        max_tokens=4000,
        openai_api_key=os.getenv("OPENAI_API_KEY")
    )

    # Define the template for generating responses
    template = """
    You are an expert assistant specializing in Indian tax information.
    Your goal is to provide detailed insights on how the tax can be saved specific to the user of Form16 based on the content of the uploaded PDF in layman terms.
    Provide relevant links in the response and try to keep the response short.
    context: {context}
    input: {input}
    answer:
    """
    prompt = PromptTemplate.from_template(template)

    # Create the chain for document combination and retrieval
    combine_docs_chain = create_stuff_documents_chain(llm, prompt)
    retrieval_chain = create_retrieval_chain(retriever, combine_docs_chain)

    # Run the chain and get the response
    response = retrieval_chain.invoke({
        "input": "Analyse the pdf and give insights."
    })

    return response.get("answer", "No insights available.")


# API route to handle PDF upload and processing
@app.post("/process-pdf/")
async def process_pdf_file(file: UploadFile = File(...)):
    try:
        # Use a temporary directory to store the uploaded PDF file
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_pdf_path = os.path.join(temp_dir, file.filename)

            # Save the uploaded PDF temporarily
            with open(temp_pdf_path, "wb") as temp_file:
                shutil.copyfileobj(file.file, temp_file)

            # Process the PDF and generate the report
            insights = process_pdf(temp_pdf_path)

        # Return the insights as a JSON response
        return JSONResponse(content={"form16_insights": insights})

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
