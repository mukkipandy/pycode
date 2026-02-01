from dotenv import load_dotenv
from langchain.agents import create_agent  # Modern agent creator[citation:1][citation:9]
from langchain.tools import tool  # Decorator to create tools[citation:9]
from langchain_chroma import Chroma
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings

# Ensure your local file uses the correct get_relevant_documents method
from redundant_filter_retriever import RedundantFilterRetriever

load_dotenv()

# 1. Setup Model, Embeddings, and Vector Store (Unchanged and still correct)
llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash")
embeddings = GoogleGenerativeAIEmbeddings(model="models/text-embedding-004")

db = Chroma(
    collection_name="my_facts",
    embedding_function=embeddings,
    persist_directory="./my_db"
)

# 2. Initialize your Custom Retriever
retriever = RedundantFilterRetriever(
    embeddings=embeddings,
    chroma=db
)


# 3. Define a Retrieval Tool for the Agent
@tool(response_format="content")  # ✅ CHANGED FROM 'content_and_artifact' to 'content'
def retrieve_context(query: str):
    """
    Retrieve relevant information from the knowledge base to help answer questions.
    Use this tool when you need factual data from the stored documents.
    """
    # Use your custom retriever
    # 🟡 IMPORTANT: Double-check your retriever's method name is 'get_relevant_documents'
    retrieved_docs = retriever._get_relevant_documents(query)

    # Format the results for the LLM
    context_text = "\n\n".join(
        f"Content: {doc.page_content}"
        for doc in retrieved_docs
    )

    # ✅ With 'content' format, we can simply return the string
    return context_text or "No relevant context found."


# 4. Define the System Prompt for the Agent
system_prompt = (
    "You are a helpful assistant with access to a knowledge base. "
    "Use the 'retrieve_context' tool to look up information needed to answer the user's question. "
    "Always ground your final answer in the retrieved context. If the context doesn't contain the answer, say so."
)

# 5. Create the Modern Agent
# The agent intelligently manages the loop of reasoning and using the tool[citation:9]
rag_agent = create_agent(
    model=llm,  # Your Gemini model
    tools=[retrieve_context],  # List of tools the agent can use[citation:1]
    system_prompt=system_prompt,
)

# 6. Invoke the Agent (Note the different input format)
result = rag_agent.invoke({
    "messages": [{
        "role": "user",
        "content": "What is an interesting fact about the English language?"
    }]
})

# 7. Extract and print the final answer robustly
final_message = result['messages'][-1]

# Method 1: Check if content is directly available as a string
if isinstance(final_message.content, str):
    print(final_message.content)
# Method 2: If content is a list of blocks (dictionaries or objects)
elif isinstance(final_message.content, list):
    for block in final_message.content:
        if isinstance(block, dict):
            # Try common dictionary keys for text
            text = block.get('text') or block.get('content') or block.get('output')
            if text:
                print(text)
        elif hasattr(block, 'text'):
            # If it's an object with a .text attribute
            print(block.text)
        elif hasattr(block, 'content'):
            # If it's an object with a .content attribute
            print(block.content)
else:
    print("Could not parse the agent's response. Full message:", final_message)