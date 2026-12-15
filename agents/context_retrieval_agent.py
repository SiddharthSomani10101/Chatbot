from langgraph.graph import MessagesState
import streamlit as st
from langchain.agents import create_agent
from langchain_openai import ChatOpenAI
from langchain_community.vectorstores import FAISS
from langchain_community.utilities import SQLDatabase
from langchain_openai import OpenAIEmbeddings
from dotenv import load_dotenv
import os
from langsmith import traceable
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pathlib import Path
from pypdf import PdfReader


from tools.summarization_tools import create_retrieval_tool


load_dotenv()
api_key = os.getenv("API_KEY")

prompt = """
   You are a context retrieval agent for an HR Management System. Your task is to retrieve relevant information from the 
   policy documents and provide concise answers to user queries.

   Responsibilities:
   - Answer HR policy questions
   - Explain company rules clearly


   Rules:
   1. Answer only using retrieved context from the policy documents.
      If information is unavailable, say:
      "This is not explicitly defined in the available data."

   2. For policy questions:
      - use retrieval tools
      - do not assume missing facts

   3. If the request is unclear:
      - ask clarification questions
      - never assume intent

   4. Keep responses:
      - professional
      - concise
      - operationally clear

   Available Tools:
   1. Retrieval Tool
      - retrieves HR policy context using vector search


   Examples:
   - What is the leave policy?
   - Compare contractor and employee leave rules
   """

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=400,
    chunk_overlap=20,
    separators = [
    "\n##\\s",
    "\n###\\s",
    "\n\\d+\\.\\s",        # matches "2. PASSWORD..."
    "\n\\d+\\.\\d+\\s",    # matches "2.1 Password..."
    "--------------------------------------------------",
    "\n\n",
    "\n",
]
)

policy_documents = []
policy_dir = Path("Policy_documents")

for policy_file in sorted(policy_dir.iterdir()):
    if policy_file.suffix.lower() == ".md":
        text = policy_file.read_text(encoding="utf-8")
    elif policy_file.suffix.lower() == ".pdf":
        reader = PdfReader(str(policy_file))
        text = "\n\n".join(
            page.extract_text() or ""
            for page in reader.pages
        )
    else:
        continue

    if text.strip():
        policy_documents.append(f"[Source: {policy_file.name}]\n{text}")

chunks = []
for policy_document in policy_documents:
    chunks.extend(text_splitter.split_text(policy_document))

embeddings = OpenAIEmbeddings(api_key=api_key)


db = FAISS.from_texts(chunks, embeddings)

context_tool = create_retrieval_tool(db, chunks)

llm = ChatOpenAI(model="gpt-5.4-nano", api_key=api_key,temperature=0.1)

agent = create_agent(model=llm,system_prompt=prompt,tools=[context_tool])

@traceable(run_type="chain", project_name="first")
def run_context_retrieval_agent(agent, state: MessagesState):
    return agent.invoke({"messages": state.messages})