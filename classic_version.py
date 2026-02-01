from dotenv import load_dotenv
from langchain_chroma import Chroma
# Corrected imports from langchain-classic
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings

# Ensure your local file uses the correct _get_relevant_documents method
from redundant_filter_retriever import RedundantFilterRetriever

load_dotenv()

# 1. Setup Model and Embeddings (This part is correct)
llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash")
embeddings = GoogleGenerativeAIEmbeddings(model="models/text-embedding-004")

# 2. Setup Vector Store (using the modern langchain-chroma package - correct)
db = Chroma(
    collection_name="my_facts",
    embedding_function=embeddings,
    persist_directory="./my_db"
)

# 3. Initialize your Custom Retriever (ensure _get_relevant_documents is defined)
retriever = RedundantFilterRetriever(
    embeddings=embeddings,
    chroma=db
)

# 4. Define the Prompt for the LLM (This part is correct)
system_prompt = (
    "Use the only given context to answer the question. "
    "If you don't know, say you don't know. "
    "Context: {context}"
)
prompt = ChatPromptTemplate.from_messages([
    ("system", system_prompt),
    ("human", "{input}"),
])

# 5. Create the Chains (Now using the corrected imports)
# This replaces the "stuff" chain type
question_answer_chain = create_stuff_documents_chain(llm, prompt)
# This replaces the deprecated RetrievalQA class
rag_chain = create_retrieval_chain(retriever, question_answer_chain)

# 6. Run the chain using .invoke()
result = rag_chain.invoke({"input": "What is an interesting fact about the English language?"})
print(result["answer"])