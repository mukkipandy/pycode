from langchain_core.callbacks import BaseCallbackHandler
from pyboxen import boxen


def boxen_print(*args, **kwargs):
    print(boxen(*args, **kwargs))


class ChatModelStartHandler(BaseCallbackHandler):
    def on_chat_model_start(self, serialized, messages, **kwargs):
        print("\n\n\n\n========= Sending Messages =========\n\n")

        # UPDATED: The 'messages' argument is now a list of lists for batching.
        # We iterate over the first (and often only) batch.
        for message in messages[0]:
            # Your color-coded printing logic remains the same.
            if message.type == "system":
                boxen_print(message.content, title=message.type, color="yellow")

            elif message.type == "human":
                boxen_print(message.content, title=message.type, color="green")

            # UPDATED: Check for 'tool_calls' instead of deprecated 'function_call'
            elif message.type == "ai" and "tool_calls" in message.additional_kwargs:
                # 'tool_calls' is a list, handle all tool calls.
                tool_calls = message.additional_kwargs["tool_calls"]
                for call in tool_calls:
                    # Structure of 'call' is now slightly different
                    func_name = call["function"]["name"]
                    func_args = call["function"]["arguments"]
                    boxen_print(
                        f"Running tool {func_name} with args {func_args}",
                        title=f"{message.type} (Tool Call)",
                        color="cyan"
                    )

            elif message.type == "ai":
                boxen_print(message.content, title=message.type, color="blue")

            elif message.type == "function":
                boxen_print(message.content, title=message.type, color="purple")

            else:
                boxen_print(message.content, title=message.type)