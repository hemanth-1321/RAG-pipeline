import os
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_community.document_loaders import PyPDFLoader
from langchain.prompts import PromptTemplate
from langchain_community.vectorstores import FAISS
from operator import itemgetter
load_dotenv()

hf_token = os.getenv("HF_TOKEN")
if hf_token:
    os.environ["HF_TOKEN"] = hf_token
else:
    raise ValueError("HF_TOKEN is not set in the environment")


GROQ_API_KEY=os.getenv("GROQ_API_KEY")
if GROQ_API_KEY:
    os.environ["GROQ_API_KEY"]
else:
    raise ValueError("HF_TOKEN is not set in the environment")


embeddings=HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

llm = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0,
    max_tokens=None,
    reasoning_format="parsed",
    timeout=None,
    max_retries=2,
)

parser=StrOutputParser()



loader=PyPDFLoader("attention.pdf")

pages=loader.load_and_split()




template="""

Answer the question based on the context below,If you cant 
answer the question,reply "I dont know"

context:{context}

Question:{question}
"""

prompt=PromptTemplate.from_template(template)

prompt.format(context="Here is Some context",question="Here is a question")
chain =prompt | llm |parser


# result=chain.invoke({
#     "context":"I am hemanth and born and bought up in karnataka. KGF",
#     "question":"where is hemanth from and what is special about the place he was born?"
# })



vector_store=FAISS.from_documents(
    pages,
    embedding=embeddings
)


retriver=vector_store.as_retriever()

# result=retriver.invoke("what are neural networks")


# print(result)



chain=(
    {
        "context":itemgetter("question")|retriver,
        "question":itemgetter("question")
    }
    |prompt
    |llm
    |parser
)



print(chain.invoke({
    "question":"what is attention"
}))
