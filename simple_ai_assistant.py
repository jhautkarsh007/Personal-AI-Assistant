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
    
    response = client.chat.completions.create(
        model=os.getenv("MODEL"),
        messages=messages,
        tools=TOOLS,
    )

    msg = response.choices[0].message
    if(msg.tool_calls):
        messages.append(msg)

        for tool_call in msg.tool_calls:
            func_name = tool_call.function.name
            func_args = json.loads(tool_call.function.arguments or "{}")

            fn = FUNCTION_NAME_TO_FUNCTION_MAP[func_name]
            result = fn(**func_args)

            messages.append({
                "role": "tool",
                "tool_call_id": tool_call.id,
                "content": str(result),
            })

        # 2nd call to LLM
        response = client.chat.completions.create(
            model=os.getenv("MODEL"),
            messages=messages,
        )

        msg = response.choices[0].message



    messages.append(
        {
            "role":"assistant",
            "content": msg.content
        }
    )
    print("Assistant : ",msg.content)