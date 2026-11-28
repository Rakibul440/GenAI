from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint


import os
from dotenv import load_dotenv

load_dotenv()

key = os.getenv("HUGGINGFACEHUB_API_TOKEN")


from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint

llm = HuggingFaceEndpoint(
  repo_id="deepseek-ai/DeepSeek-R1-0528",
  task="text-generation",
  max_new_tokens=512,
  do_sample=False,
  repetition_penalty=1.03,
  provider="auto", 
)


model = ChatHuggingFace(llm=llm)
result = model.invoke("Explain AI in 3 sentence.")
print(result.content)