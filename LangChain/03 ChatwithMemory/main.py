import torch
from langchain_huggingface import HuggingFacePipeline,ChatHuggingFace
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage

from colorama import Fore, Back, Style, init
import re

init(autoreset=True)

MODEL_PATH = "D:/GenAI/local-llm/models/Qwen3-1.7B"

# Load the model
llm = HuggingFacePipeline.from_model_id(
    model_id=MODEL_PATH,
    task="text-generation",
    device_map="auto",
    model_kwargs={"dtype": torch.float16},
    pipeline_kwargs={
        "max_new_tokens": 512,
        "do_sample": True,
        "temperature": 0.7,
        "top_p": 0.9,
        "return_full_text": False,
    }
)

chat_model = ChatHuggingFace(llm=llm)

SYSTEM_MESSAGE = SystemMessage(
    content=(
        "You are a helpful Python tutor for a CSE student. "
        "Give clear, beginner-friendly explanations with examples."
    )
)


# conversation holds all messages so far
conversetions_history = [SYSTEM_MESSAGE]
print(Fore.BLUE + "Chat started! Type 'quit' to exit, 'clear' to reset conversation.\n")
print("=" * 60)

while True :
    user_input = input("\nYou: ").strip()
    
    if user_input.lower() == "quit" :
        print(Fore.RED + "Goodbye!")
        break
    if user_input.lower() == "clear" :
        conversetions_history = [SYSTEM_MESSAGE]
        print(Fore.YELLOW +"[Conversation history cleared]")
        continue
    if not user_input :
        continue
    
    conversetions_history.append(HumanMessage(content=user_input))
    print(Fore.CYAN +"\nAssistant: ", end="", flush=True)
    
    
    response = chat_model.invoke(conversetions_history)
    cleaned_text = re.sub(r"<think>.*?</think>", "", response.content, flags=re.DOTALL)
    print(Fore.LIGHTCYAN_EX + cleaned_text)
    
    # Add the model reply to  the history
    conversetions_history.append(AIMessage(content=response.content))
    