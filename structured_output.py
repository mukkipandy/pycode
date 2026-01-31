from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_deepseek import ChatDeepSeek
from pydantic import BaseModel, Field

load_dotenv()


# 1. Define the desired output structure using Pydantic
class CodeResponse(BaseModel):
    task_description: str = Field(description="A brief description of the task performed")
    code: str = Field(description="The actual code written for the task")


# 2. Initialize the LLM
# llm = ChatGoogleGenerativeAI(model="gemini-2.0-flash", temperature=0)
llm = ChatDeepSeek(model="deepseek-chat", temperature=0)
# llm = ChatOllama(model="gemma3:270m", temperature=0)  # Example for Ollama

# 3. Create a model that is forced to use the structure
structured_llm = llm.with_structured_output(CodeResponse)

# 4. Define the code prompt template
code_prompt = ChatPromptTemplate.from_template(
    "Write a short {language} function for the following: {task}"
)

# 5. Build the chain
chain = code_prompt | structured_llm

# 6. Run the chain
result = chain.invoke({
    "language": "python",
    "task": "return a factorial of a number"
})

# 7. Print the formatted result
print(f"Task Done: {result.task_description}")
print("-" * 20)
print(f"Code Written:\n{result.code}")
