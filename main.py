from dotenv import load_dotenv
from langchain_core.messages import HumanMessage
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0)


def call_llm():
    messages = [HumanMessage(content="Write a short poem about the sunrise.")]
    result = llm.invoke(messages)
    print(result.content)


if __name__ == '__main__':
    call_llm()
