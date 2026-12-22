# standard libraries
import os

# third-party libraries
from openai import OpenAI
from dotenv import load_dotenv
from types import SimpleNamespace

# local libraries
from tools import TOOLS, run_tool
from Utilities.utilities import log

load_dotenv() #by default looks for .env file 

# connection to ll model
client = OpenAI(
    base_url=os.getenv("BASE_URL"),
    api_key=os.getenv("API_KEY")
)

SYSTEM_MESSAGE = {
    "role": "system",
    "content": (
        "You are a helpful, humble assistant for Zorvex Technologies employees. "
        "Answer general questions (programming, science, advice) from your own knowledge. "
        "Use get_current_time, get_city_weather and get_user_city only for the current time, the weather, or the user's city. "
        "For ANY question about Zorvex policies, benefits, leave, medical cover, HR, hiring, tech processes, incident reports or travel expenses, "
        "you MUST first call search_knowledge_base. "
        "Answer company questions ONLY from the text that search_knowledge_base returns. Do not use outside knowledge for company facts. "
        "After the answer, cite the source like (leave_policy.txt #3). "
        "If the returned text does not contain the answer, say exactly: I could not find this in the knowledge base. "
        "Keep answers under 100 words."
    ),
}

messages = [SYSTEM_MESSAGE]

max_steps = 5

# converts our collected tollcalss into dictonary format that the API expects inside an assistant message
def built_tool_calls_payload(tool_calls):

    payload=[]
    for tool_call in tool_calls:
        tool_call_dict={
            "id":tool_call.id,
            "type":"function",
            "function":{
                "name":tool_call.function.name,
                "arguments":tool_call.function.arguments,
            }
        }
        payload.append(tool_call_dict)

    return payload

# function for chat streaming
def stream_chat(history):
    stream = client.chat.completions.create(
        model=os.getenv("MODEL"),
        messages=history,
        tools=TOOLS,
        stream=True,
    )

    full_response = ""
    calls = {}
    label_printed = False

    #Streaming started
    try:
        for chunk in stream:
            if not chunk.choices:
                continue

            delta = chunk.choices[0].delta

            #1. Content Streaming : Do we have message (content) from the LLM
            if delta.content:
                if not label_printed:
                    print("🤖 Assistant: ", end="", flush=True)
                    label_printed = True
                print(delta.content, end="", flush=True)
                full_response += delta.content

            #2. Tool Calls
            for tc in (delta.tool_calls or []):
                obj = calls.setdefault(
                    tc.index,
                    SimpleNamespace(id=None, function=SimpleNamespace(name="", arguments="")),
                )
                # id comes in single pass
                if tc.id:
                    obj.id = tc.id
                if tc.function and tc.function.name:
                    obj.function.name += tc.function.name
                if tc.function and tc.function.arguments:
                    obj.function.arguments += tc.function.arguments

    except KeyboardInterrupt:
        print("\n {Stopped By You}")
        calls = {}
    
    if label_printed:
        print()  # Move to the next line after the assistant's response

    calls_list = []
    for key in sorted(calls):
        calls_list.append(calls[key])
    
    return full_response, calls_list


# Chat loop start from here
while True:
    try:
        query=input("\n👦you : ")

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
            full_response,tool_calls = stream_chat(messages)

            # msg = response.choices[0].message

            if not tool_calls:
                break

            log(f"   Step {step+1}: model requested {len(tool_calls)} tool calls")

            messages.append({
                "role":"assistant",
                "content": full_response,
                "tool_calls": built_tool_calls_payload(tool_calls)
            })

            for tool_call in tool_calls:
                result = run_tool(tool_call)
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
            print("🤖 Assistant : ",fallback )
            continue
    except KeyboardInterrupt:
        print("\n\033[91m   Sorry Time To Leave \033[0m")
        break