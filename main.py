from dotenv import load_dotenv
from langchain_classic.agents import AgentExecutor
from langchain_classic.agents import create_tool_calling_agent
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.messages import SystemMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder, HumanMessagePromptTemplate
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_deepseek import ChatDeepSeek

from handlers.chat_model_start_handler import ChatModelStartHandler
from tools.report import write_report_tool
from tools.sql import run_query_tool, list_tables, describe_tables_tool

load_dotenv()

handler = ChatModelStartHandler()
chat = ChatDeepSeek(
    model="deepseek-chat",
    temperature=0,
    callbacks=[handler]
)

tables = list_tables()

prompt = ChatPromptTemplate.from_messages([
    SystemMessage(content=(
        "You are an AI that has access to a SQLite database.\n"
        f"The database has tables of: {tables}\n"
        "Do not make any assumptions about what tables exist "
        "or what columns exist. Instead, use the 'describe_tables' function"
    )),
    MessagesPlaceholder(variable_name="chat_history"),
    HumanMessagePromptTemplate.from_template("{input}"),
    MessagesPlaceholder(variable_name="agent_scratchpad")
])

message_history = InMemoryChatMessageHistory()

tools = [
    run_query_tool,
    describe_tables_tool,
    write_report_tool
]

agent = create_tool_calling_agent(
    llm=chat,
    prompt=prompt,
    tools=tools
)

# Create AgentExecutor directly (not create_agent_executor)
agent_executor = AgentExecutor(
    agent=agent,
    tools=tools,
    verbose=True,  # Optional: for debugging
    handle_parsing_errors=True  # Optional: better error handling
)

# Wrap with message history for memory support
agent_with_chat_history = RunnableWithMessageHistory(
    agent_executor,
    lambda session_id: message_history,  # Use the same history for all sessions
    input_messages_key="input",
    history_messages_key="chat_history",
)

# Execute with session_id for memory
agent_with_chat_history.invoke(
    {"input": "How many orders are there? Write the result to an html report."},
    config={"configurable": {"session_id": "default"}}
)

agent_with_chat_history.invoke(
    {"input": "Repeat the exact same process for users."},
    config={"configurable": {"session_id": "default"}}
)
