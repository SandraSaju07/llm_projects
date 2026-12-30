import mlflow
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.documents import Document
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_community.retrievers import BM25Retriever
from mlflow.entities import Document as MLflowDocument

load_dotenv()

# Connect to the existing MLflow Server
mlflow.set_tracking_uri("http://127.0.0.1:5000")

# Create a separate experiment for the GenAI application
mlflow.set_experiment("customer-support-genai")

# Enable automatic LangChain tracing
mlflow.langchain.autolog()

# Initialize Groq LLM
llm = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0
)

# Knowledge base: sample customer support documents
documents = [
    Document(
        page_content="Customers can request a refund within 30 days of purchase.",
        metadata={"source": "refund_policy"},
    ),
    Document(
        page_content="Refunds are processed within 5 to 7 business days after approval.",
        metadata={"source": "refund_processing"},
    ),
    Document(
        page_content="Products must be unused and returned in their original packaging.",
        metadata={"source": "return_conditions"},
    ),
    Document(
        page_content="Customers can contact support through email or live chat.",
        metadata={"source": "support_channels"},
    ),
    Document(
        page_content="Digital subscriptions can be cancelled at any time.",
        metadata={"source": "subscription_policy"},
    ),
]

# Create retriever
retriever = BM25Retriever.from_documents(
    documents,
    k=2
)

registered_prompt = mlflow.genai.load_prompt(
    "prompts:/customer-support-rag-prompt/1"
)

prompt = ChatPromptTemplate.from_template(
    registered_prompt.to_single_brace_format()
)

# Explicitly mark retrieval as RETRIEVER span
@mlflow.trace(span_type="RETRIEVER")
def retrieve_docs(query: str):
    docs = retriever.invoke(query)

    return [
        MLflowDocument(
            id=doc.metadata["source"],
            page_content=doc.page_content,
            metadata=doc.metadata,
        )
        for doc in docs
    ]

# Trace the complete RAG application
@mlflow.trace
def rag_app(query: str, prompt_override=None):
    docs = retrieve_docs(query)

    context = "\n\n".join(
        doc.page_content for doc in docs
    )

    active_prompt = prompt_override or prompt

    chain = active_prompt | llm | StrOutputParser()

    response = chain.invoke({
        "context": context,
        "question": query,
    })

    return {"response": response}

if __name__ == "__main__":
    question = "what is the refund period?"

    result = rag_app(question)

    print(f"Question: {question}")
    print(f"Answer: {result["response"]}")