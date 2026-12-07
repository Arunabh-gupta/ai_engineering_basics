from openai import OpenAI
import json
from llm_client import llm_client
from pathlib import Path

# Get the directory of the current script, then navigate to the file
file_path = Path(__file__).parent / "tools.json"
tools = None

with file_path.open("r", encoding="utf-8") as f:
    tools = json.load(f)

