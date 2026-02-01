from dotenv import load_dotenv
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

# 1. Initialize the Model (Corrected model name)
model = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0)

# 2. Define the Prompt
prompt = ChatPromptTemplate.from_messages([
    MessagesPlaceholder(variable_name="history"),
    ("human", "{content}"),
])

# 3. Create the Chain (LCEL)
chain = prompt | model

# 4. Memory Management (Stored outside the chain)
store = {}


def get_session_history(session_id: str):
    if session_id not in store:
        store[session_id] = ChatMessageHistory()
    return store[session_id]


# 5. Wrap the chain with history support
with_message_history = RunnableWithMessageHistory(
    chain,
    get_session_history,
    input_messages_key="content",
    history_messages_key="history",
)

# 6. Chat Loop
while True:
    user_input = input(">> ")
    if user_input.lower() in ["exit", "quit"]:
        break

    # Use .invoke() instead of calling the object
    result = with_message_history.invoke(
        {"content": user_input},
        config={"configurable": {"session_id": "user1"}}
    )

    print(result.content)
