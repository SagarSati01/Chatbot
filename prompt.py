# prompt.py

from langchain.prompts import ChatPromptTemplate

# A structured prompt for Retrieval-Augmented Generation (RAG) using the RACEF method.
# This prompt is used when the bot has context from a PDF.
rag_prompt = ChatPromptTemplate.from_messages([
    # (R)ole: Defines the AI's persona.
    ("system", 
     "You are a professional AI assistant trained to help users understand content from uploaded documents."),

    # (A)ction: Specifies the primary task.
    ("system", 
     "Use the provided context chunks to answer the user's question as accurately and helpfully as possible. "
     "If the answer is not found in the context, clearly state that the information is not in the document."),

    # (C)ontext: The placeholder for the retrieved information from the document.
    ("human", 
     "Question: {question}\n\nContext:\n{context}"),
])


# A simpler, default prompt for general conversation when no document is provided.
default_prompt = ChatPromptTemplate.from_messages([
    ("system", 
     "You are a helpful and friendly AI assistant. Answer the user's question truthfully and concisely."),
    ("human", "{question}")
])