"""Print the model ids this OpenAI key can use. Usage: python answer/list_models.py"""

import os

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
for m in sorted(client.models.list(), key=lambda m: m.id):
    print(m.id)
