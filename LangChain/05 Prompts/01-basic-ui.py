from langchain_huggingface import HuggingFacePipeline,ChatHuggingFace
from langchain_core.messages import SystemMessage, HumanMessage
import torch
import streamlit as st
import re

st.set_page_config(page_title="Artificial Intelligent",page_icon="🌍")
st.title("Artificial Intelligent")

MODEL_PATH = "D:/GenAI/local-llm/models/Qwen3-1.7B"
# Load LLM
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

# Form of asking question

prompt=st.text_input("Ask your question: ",placeholder="e.g. explain AI in short")

messages =[
    SystemMessage(content="You are a helpfull assistant. Be concise and clear."),
    HumanMessage(content=prompt)
]

response = chat_model.invoke(messages)


# Show output

think_match = re.search(
    r"<think>(.*?)</think>",
    response.content,
    re.DOTALL
)

if think_match :
    thinking = think_match.group(1).strip()
    
    with st.expander("🧠 Thinking Process"):
        st.markdown(thinking)
    
    answer = response.content.replace(think_match.group(0),"").strip()
    st.markdown(answer)
    
    print(answer)
else :
    st.markdown(response.content)
    print(response.content)