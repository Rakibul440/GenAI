from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint

# from dotenv import load_dotenv

# load_dotenv()

import getpass
import os

os.environ["HUGGINGFACEHUB_API_TOKEN"] = getpass.getpass(
    "Enter your Hugging Face API key: "
)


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
result = model.invoke("What is the capital of India?")
print(result.content)