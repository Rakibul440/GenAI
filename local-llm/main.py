import torch
from langchain_huggingface import HuggingFacePipeline,ChatHuggingFace
from langchain_core.messages import SystemMessage, HumanMessage

MODEL_PATH = "./models/Qwen3-1.7B"
print("Loading Model...(This may take a while)")

llm = HuggingFacePipeline.from_model_id(
    model_id =  MODEL_PATH,
    task="text-generation",
    device_map="auto",
    model_kwargs={
        "dtype":torch.float16,
    },
    pipeline_kwargs={
        "max_new_tokens" : 512,
        "do_sample" : True,
        "temperature" : 0.7,
        "top_p":0.9,
        "return_full_text" : False
    }
)
print("Model loaded! Now Wrapping in ChatHuggingFace...")
chat_model = ChatHuggingFace(llm=llm)


prompt = input("Enter your prompt : ")

messages =[
    SystemMessage(content="You are a helpfull assistant. Be concise and clear."),
    HumanMessage(content=prompt)
]

print("\nSending prompt to model...\n")
response = chat_model.invoke(messages)

print("=" * 60)
print("Model Response:")
print("=" * 60)

print(response.content)