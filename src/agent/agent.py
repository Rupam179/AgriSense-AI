"""
Gemini-based agent that orchestrates the tools in tools.py to turn a raw
CV model prediction into actionable, localized farmer advice.

Usage (standalone test):
    python -m src.agent.agent
"""

import os
from google import genai
from google.genai import types
from dotenv import load_dotenv

from src.agent.tools import get_weather, get_market_price, get_fertilizer_advice

load_dotenv()

_client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
_tools = types.Tool(function_declarations=[
    {
        "name": "get_weather",
        "description": "Fetch current weather for a city, useful for spray/irrigation timing advice.",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        },
    },
    {
        "name": "get_market_price",
        "description": "Look up the current market price per kg for a crop.",
        "parameters": {
            "type": "object",
            "properties": {"crop": {"type": "string"}},
            "required": ["crop"],
        },
    },
    {
        "name": "get_fertilizer_advice",
        "description": "Return treatment/fertilizer advice for a diagnosed crop disease label.",
        "parameters": {
            "type": "object",
            "properties": {"disease_label": {"type": "string"}},
            "required": ["disease_label"],
        },
    },
])

_TOOL_MAP = {
    "get_weather": get_weather,
    "get_market_price": get_market_price,
    "get_fertilizer_advice": get_fertilizer_advice,
}


def advise_farmer(disease_label: str, confidence: float, city: str, crop: str, language: str = "English") -> str:
    prompt = (
        f"A farmer's crop was scanned and diagnosed as: {disease_label} (confidence {confidence:.0%}). "
        f"Crop type: {crop}. Farmer's location: {city}. "
        f"Use the available tools to check the weather and the market price, then combine that with "
        f"fertilizer/treatment advice to give the farmer clear, practical, numbered next steps. "
        f"Respond in {language}, in simple language a smallholder farmer can act on immediately. Keep it under 200 words."
    )

    contents = [types.Content(role="user", parts=[types.Part(text=prompt)])]

    while True:
        response = _client.models.generate_content(
            model="gemini-2.0-flash",
            contents=contents,
            config=types.GenerateContentConfig(tools=[_tools]),
        )
        candidate = response.candidates[0]
        contents.append(types.Content(role="model", parts=candidate.content.parts))

        # Check for function calls
        fn_calls = [p for p in candidate.content.parts if p.function_call]
        if not fn_calls:
            # Final text response
            return "".join(p.text for p in candidate.content.parts if p.text)

        # Execute each tool call and feed results back
        tool_results = []
        for part in fn_calls:
            fn = part.function_call
            result = _TOOL_MAP[fn.name](**dict(fn.args))
            tool_results.append(types.Part(
                function_response=types.FunctionResponse(name=fn.name, response={"result": result})
            ))
        contents.append(types.Content(role="user", parts=tool_results))


if __name__ == "__main__":
    result = advise_farmer(
        disease_label="Tomato___Early_blight",
        confidence=0.94,
        city="Kolkata",
        crop="tomato",
        language="English",
    )
    print(result)
