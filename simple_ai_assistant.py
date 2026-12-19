from openai import OpenAI
from dotenv import load_dotenv
from tools import TOOLS,FUNCTION_NAME_TO_FUNCTION_MAP
import os
import json

load_dotenv() #by default looks for .env file 

client = OpenAI(
    base_url=os.getenv("BASE_URL"),
    api_key=os.getenv("API_KEY")
)

messages = []

# role : system
# message.append(
#     {
#         "role":"system",
#         "content": "Act like a humble agent and respond always under 30 words"
#     }
# )

max_steps = 5

while True:
    query=input("\nyou : ")

    if query.lower() in ["exit","bye","quit","goodbye"]:
        break

    messages.append(
        {
            "role":"user",
            "content": query
        }
    )
    # chained tool calling OR Agent loop
    for step in range(max_steps):
        response = client.chat.completions.create(
            model=os.getenv("MODEL"),
            messages=messages,
            tools=TOOLS,
        )

        msg = response.choices[0].message

        if not msg.tool_calls:
            break

        messages.append(msg)

        for tool_call in msg.tool_calls:
            func_name = tool_call.function.name
            func_args={}

            try:
                func_args = json.loads(tool_call.function.arguments or "{}")
                fn = FUNCTION_NAME_TO_FUNCTION_MAP[func_name]
                result = fn(**func_args)

            except Exception as e:
                result=f"Error while running {func_name}:{e}"

            messages.append({
                "role": "tool",
                "tool_call_id": tool_call.id,
                "content": str(result),
            })
    # this else runs when loop ends normally without break............ 
    else:
        # Ran out of steps. The model never gave the final answer...
        fallback = " Sorry, I couldn't finish this within the given step limit"
        messages.append({
            "role":"assistant",
            "content":fallback,
        })
        print("Assistant : ",fallback )
        continue
    messages.append(
        {
            "role":"assistant",
            "content": msg.content
        }
    )
    print("Assistant : ",msg.content)