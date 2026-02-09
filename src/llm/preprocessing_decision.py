import json
import requests

OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL_NAME = "llama3.1:8b"

SYSTEM_PROMPT = """
You are an AutoML preprocessing decision engine.

Rules:
- You DO NOT preprocess data.
- You DO NOT access raw datasets.
- You ONLY reason over dataset metadata.
- You MUST output valid JSON only.

Allowed values:
- numerical imputation: mean, median, none
- categorical imputation: most_frequent, none
- encoding: one_hot, label
- scaling: standard, minmax, none
"""

def decide_preprocessing(metadata: dict) -> dict:
    """
    Uses local Ollama LLM to decide preprocessing strategies.
    """

    prompt = f"""
Dataset metadata:
{json.dumps(metadata, indent=2)}

Based on the metadata, decide preprocessing strategies.

Return ONLY JSON in this schema:

{{
  "imputation": {{
    "numerical": "",
    "categorical": ""
  }},
  "encoding": {{
    "categorical": ""
  }},
  "scaling": "",
  "reasoning": {{
    "missing_values_detected": true/false,
    "mixed_feature_types": true/false,
    "high_cardinality_detected": true/false
  }}
}}
"""

    payload = {
        "model": MODEL_NAME,
        "prompt": SYSTEM_PROMPT + prompt,
        "stream": False
    }

    response = requests.post(OLLAMA_URL, json=payload)
    response.raise_for_status()

    raw_output = response.json()["response"]

    # Extract JSON safely
    start = raw_output.find("{")
    end = raw_output.rfind("}") + 1

    if start == -1 or end == -1:
        raise ValueError("LLM did not return JSON:\n" + raw_output)

    json_text = raw_output[start:end]

    return json.loads(json_text)
