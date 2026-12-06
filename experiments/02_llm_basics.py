import os

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

load_dotenv()

llm = ChatOpenAI(
    model=os.environ["OPENAI_MODEL"]
)

response = llm.invoke(
    "Explain what a refund is in one sentence."
)

print("Response type:", type(response))
print("Content:", response.content)
print("Usage:", response.usage_metadata)