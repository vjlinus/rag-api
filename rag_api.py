from fastapi import FastAPI
from pydantic import BaseModel
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
import uvicorn

app = FastAPI()

# ---------------------------
# Load your PDF and prepare RAG
# ---------------------------
loader = PyPDFLoader("your_file.pdf")
documents = loader.load()

splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
chunks = splitter.split_documents(documents)

embeddings =  HuggingFaceEmbeddings(model_name="sentence-transformers/paraphrase-MiniLM-L3-v2")

vectorstore = FAISS.from_documents(chunks, embeddings)
retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

template = ChatPromptTemplate.from_template(
    "Use the following context to answer the question.\n\n"
    "Context:\n{context}\n\n"
    "Question: {question}\n\n"
    "If the answer is not in the PDF, say 'The document does not mention this.'"
)

llm = ChatGroq(model="llama-3.3-70b-versatile")
chain = template | llm

# ---------------------------
# Input schema
# ---------------------------
class Question(BaseModel):
    question: str

# ---------------------------
# API endpoint
# ---------------------------
@app.post("/ask")
def ask_question(data: Question):

    results = retriever.invoke(data.question)
    context = "\n".join([doc.page_content for doc in results])

    answer = chain.invoke({"context": context, "question": data.question})

    return {
        "answer": answer.content
    }

# For local testing
if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=10000)
