from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

# 1. Initialize the Language Model
llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0)

# 2. Define the prompt template
prompt = ChatPromptTemplate.from_template("Write a very short {language} function that will {task}")

# 3. Combine them into a runnable sequence
chain = prompt | llm

# 4. Run the chain with input
response = chain.invoke(
    {
        "language": "python",
        "task": "return a factorial of a number",
    }
)

print(response)
