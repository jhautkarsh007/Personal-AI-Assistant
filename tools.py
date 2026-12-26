# standard libraries
import os
import json

# third-party libraries
from datetime import datetime
import requests

# local libraries
from Utilities.utilities import log
from search_chromedb import search

def get_current_time():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

def get_city_weather(city):
    url = f"https://wttr.in/{city}?format=3"
    response = requests.get(url, timeout=10)
    response.raise_for_status() #This will raise HTTPError if something goes wrong
    return response.text


def get_user_city():
    # Optional manual override in .env (e.g. USER_CITY=Pune)
    override = os.getenv("USER_CITY")
    if override:
        return override.strip()

    try:
        resp = requests.get("https://ipinfo.io/json", timeout=5)
        resp.raise_for_status()
        data = resp.json()
        city = data.get("city")
        if city:
            return city
    except requests.RequestException:
        pass

    # Fallback if offline or rate-limited
    return "Delhi"

def search_knowledge_base(query):
    results = search(query, 2)

    # Debug Mode
    # log(f"📚 Knowledge base search: {query}")
    # for r in results:
    #     log(f"   {r['source']} #{r['chunk_id']}")

    blocks = []
    for r in results:
        sourceFileName = r['source']
        chunkId        = r['chunk_id']
        chunkText      = r['text']

        header = f"[{sourceFileName} #{chunkId}]"
        block  = f"{header}\n{chunkText}"
        blocks.append(block)

    return "\n\n".join(blocks)


def convert_currency(amount, from_currency, to_currency):
    from_currency = from_currency.upper().strip()
    to_currency = to_currency.upper().strip()

    if from_currency == to_currency:
        return f"{amount} {from_currency} = {amount} {to_currency}"

    url = "https://api.frankfurter.app/latest"
    params = {"amount": amount, "from": from_currency, "to": to_currency}
    resp = requests.get(url, params=params, timeout=10)
    resp.raise_for_status()

    converted = resp.json()["rates"][to_currency]
    return f"{amount} {from_currency} = {converted:.2f} {to_currency}"

TOOLS = [
    {
        "type" : "function",
        "function" : {
            "name" : "get_current_time",
            "description" : "Returns the current date and time as a formatted string.",
            "parameters" : { "type" : "object", "properties" : {}},
        },
    },
    {
        "type" : "function",
        "function" : {
            "name" : "get_city_weather",
            "description" : "Returns the current weather for a given city.",
            "parameters" : {
                "type" : "object",
                "properties" : {
                    "city" : {
                        "type" : "string",
                        "description" : "City to get the weather for.",
                    }
                },
                "required": ["city"]
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_user_city",
            "description": "Detects and returns the user's current city automatically.",
            "parameters": {
                "type": "object",
                "properties": {},
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_knowledge_base",
            "description" : "Searches the Zorvex Technologies company knowledge base: leave, medical, HR, hiring, tech, incident "
                            "reports and travel expense policies. Use it for any question about company policies or documents. "
                            "Returns the most relevant passages with their source.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "The user's question, rewritten as a short, self-contained search query.",
                    }
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "convert_currency",
            "description": "Converts an amount from one currency to another using live exchange rates (e.g., USD to INR).",
            "parameters": {
                "type": "object",
                "properties": {
                    "amount": {
                        "type": "number",
                        "description": "The numeric amount to convert.",
                    },
                    "from_currency": {
                        "type": "string",
                        "description": "3-letter source currency code (e.g., 'USD', 'EUR', 'INR').",
                    },
                    "to_currency": {
                        "type": "string",
                        "description": "3-letter target currency code (e.g., 'INR', 'USD', 'GBP').",
                    },
                },
                "required": ["amount", "from_currency", "to_currency"],
            },
        },
    },
]

def run_tool(tool_call):
    func_name = tool_call.function.name
    func_args={}
    
    try:
        func_args = json.loads(tool_call.function.arguments or "{}")
        log(f"  🔧 Calling tool: {func_name} with args: {func_args}")
        fn = FUNCTION_NAME_TO_FUNCTION_MAP[func_name]
        result = fn(**func_args)

    except Exception as e:
        result=f"Error while running {func_name}:{e}"

    log(f"    ↳ {result}")
    return result

FUNCTION_NAME_TO_FUNCTION_MAP = {
    "get_current_time" : get_current_time,
    "get_city_weather" : get_city_weather,
    "get_user_city" : get_user_city,    
    "search_knowledge_base" : search_knowledge_base,
    "convert_currency": convert_currency,
}