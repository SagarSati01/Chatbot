import os
import shutil
from dotenv import load_dotenv
from typing import List

import chainlit as cl
from chainlit.types import AskFileResponse

import google.generativeai as genai
from langchain.prompts import ChatPromptTemplate
from langchain_community.document_loaders import PDFPlumberLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.utilities.tavily_search import TavilySearchAPIWrapper

# Import prompts from our other file
from prompt import rag_prompt, default_prompt

# Load environment variables from .env file
load_dotenv()
genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))

# --- GLOBAL CONFIGURATION ---
GEMINI_MODEL = genai.GenerativeModel("gemini-1.5-flash")
EMBEDDING_MODEL = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
CHROMA_DIR = "chroma_db"
TEXT_SPLITTER = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)

# --- HELPER FUNCTIONS ---

def process_and_store_pdf(file: AskFileResponse) -> Chroma:
    """Loads, chunks, embeds, and stores a PDF file in a Chroma vector store."""
    loader = PDFPlumberLoader(file.path)
    documents = loader.load()
    
    chunks = TEXT_SPLITTER.split_documents(documents)
    if not chunks:
        raise ValueError("❌ No text could be extracted from the PDF.")
        
    # Add source metadata to each chunk for reference
    for i, doc in enumerate(chunks):
        doc.metadata["source"] = f"{file.name} (Page {doc.metadata.get('page', i)})"
        
    # Clean up old database if it exists
    if os.path.exists(CHROMA_DIR):
        shutil.rmtree(CHROMA_DIR)
        
    vectorstore = Chroma.from_documents(
        documents=chunks, 
        embedding=EMBEDDING_MODEL, 
        persist_directory=CHROMA_DIR
    )
    return vectorstore

def perform_web_search(query: str) -> str:
    """Performs a web search using Tavily and returns the context."""
    search = TavilySearchAPIWrapper()
    results = search.results(query)
    context = ""
    if isinstance(results, list) and results:
        content = results[0].get("content", "")
        url = results[0].get("url", "")
        context = f"{content}\n\n(Source: {url})"
    return context

# --- CHAINLIT UI LOGIC ---

@cl.on_chat_start
async def on_chat_start():
    """Initializes the chat session."""
    cl.user_session.set("retriever", None)
    await cl.Message(
        content="👋 Hi! I'm your AI assistant. Ask me anything, or type `upload pdf` to chat with a document."
    ).send()

@cl.on_message
async def on_message(message: cl.Message):
    """Handles incoming user messages."""
    query = message.content.strip()
    retriever = cl.user_session.get("retriever")

    # --- PDF Upload Logic ---
    if query.lower() == "upload pdf":
        files = await cl.AskFileMessage(
            content="📎 Please upload a PDF file to begin.",
            accept=["application/pdf"],
            max_size_mb=20,
            timeout=180, # Wait for 3 minutes
        ).send()

        if files:
            file = files[0]
            msg = cl.Message(content=f"📚 Processing `{file.name}`...")
            await msg.send()
            
            try:
                vectorstore = await cl.make_async(process_and_store_pdf)(file)
                cl.user_session.set("retriever", vectorstore.as_retriever())
                await cl.Message(content=f"✅ `{file.name}` is ready. You can now ask questions about it!").send()
            except Exception as e:
                await cl.Message(content=f"An error occurred: {e}").send()
        return

    # --- Response Generation Logic ---
    final_prompt = default_prompt
    context = ""
    source_message = "🤖 Answer based on my **general knowledge**."
    
    # Priority 1: Use PDF context if available
    if retriever:
        docs = retriever.invoke(query)
        if docs:
            context = "\n\n".join(doc.page_content for doc in docs)
            final_prompt = rag_prompt
            source_message = "📘 Answer based on the **uploaded PDF**."

    # Priority 2: Use Web Search for specific keywords (if no PDF context was found)
    WEB_KEYWORDS = ["latest", "news", "current", "today", "update"]
    if not context and any(keyword in query.lower() for keyword in WEB_KEYWORDS):
        context = perform_web_search(query)
        if context:
            final_prompt = rag_prompt # Use RAG prompt for search results too
            source_message = "🌐 Answer based on a **web search**."
            
    # Format the prompt with the question and any found context
    formatted_prompt = final_prompt.format_messages(question=query, context=context)
    prompt_text = "\n".join([msg.content for msg in formatted_prompt])
    
    # Stream the final response from Gemini
    msg = cl.Message(content="")
    await msg.send()
    
    stream = GEMINI_MODEL.generate_content(prompt_text, stream=True)
    for chunk in stream:
        if chunk.text:
            await msg.stream_token(chunk.text)
    
    await msg.update()
    await cl.Message(content=source_message).send()