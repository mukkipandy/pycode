from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_deepseek import ChatDeepSeek
from pydantic import BaseModel, Field

load_dotenv()


# 1. Define Structured Schemas
class CodeResponse(BaseModel):
    task_description: str = Field(description="Summary of what the code does")
    code: str = Field(description="The source code only")


class TestResponse(BaseModel):
    test_code: str = Field(description="Unit tests for the provided code")


# 2. Initialize LLM (DeepSeek)
llm = ChatDeepSeek(model="deepseek-chat", temperature=0)

# 3. Create the two specialized Chains
code_chain = (
        ChatPromptTemplate.from_template("Write a {language} function for: {task}")
        | llm.with_structured_output(CodeResponse)
)

test_chain = (
        ChatPromptTemplate.from_template("Write unit tests in {language} for this code:\n{code}")
        | llm.with_structured_output(TestResponse)
)

# 4. Sequential Workflow
# We use 'assign' to carry forward the results from the first step to the second
full_chain = (
    # Step 1: Keep original inputs AND generate code
        RunnablePassthrough.assign(
            code_obj=code_chain
        )
        # Step 2: Use the code and the original 'language' to generate tests
        | RunnablePassthrough.assign(
    test_obj=lambda x: test_chain.invoke({
        "code": x["code_obj"].code,
        "language": x["language"]  # Pulled from original input!
    })
)
)

# 5. Execute
result = full_chain.invoke({
    "language": "python",
    "task": "calculate the factorial of a number"
})

#print(result)
# 6. Print the three specific things you requested
print(f"1> TASK DEFINITION:\n{result['task']}")
print(f"\n2> CODE:\n{result['code_obj'].code}")
print(f"\n3> TEST CASES:\n{result['test_obj'].test_code}")
