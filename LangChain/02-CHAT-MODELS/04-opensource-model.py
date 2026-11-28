from dotenv import load_dotenv
from langchain_openrouter import ChatOpenRouter
import os

load_dotenv()

# create llm
llm = ChatOpenRouter(
    model=os.getenv("OPENROUTER_MODEL"),
    temperature=0.7,
    max_tokens=500
)

response = llm.invoke(
    "Write a poem."
)

print(response.content)