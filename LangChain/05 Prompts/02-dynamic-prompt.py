from langchain_huggingface import ChatHuggingFace, HuggingFacePipeline
from langchain_core.messages import SystemMessage,HumanMessage
from langchain_core.prompts import PromptTemplate  #  will help in prompt Templates
import  streamlit as st
import torch
import re

st.set_page_config(page_title="Artificial Intelligence",page_icon="AI")
st.title("Artificial Intelligence")

# Model Path
MODEL_PATH = "D:/GenAI/local-llm/models/Qwen3-1.7B"

# Options
paper_options = [
    "Attention Is All You Need",
    "BERT: Pre-training of Deep Bidirectional Transformers",
    "GPT-3: Language Models are Few-Shot Learners",
    "Diffusion Models Beat GANs on Image Synthesis"
]

style_options = [
    "Beginner-Friendly",
    "Technical",
    "Code-Oriented",
    "Mathematical"
]

length_options = [
    "Short (1-2 paragraphs)",
    "Medium (3-5 paragraphs)",
    "Long (detailed explanation)"
]

# Let's create a dropdown
with st.form("research_paper_form", clear_on_submit=True):

    paper_input = st.selectbox(
        "Choose Research paper",
        paper_options
    )

    style_input = st.selectbox(
        "Choose a style",
        style_options
    )

    length_input = st.selectbox(
        "Choose length of the response",
        length_options
    )
    submitted = st.form_submit_button(label="Summarize")


# Prompt Templates
prompt_template = PromptTemplate(
    input_variables=["paper_input", "style_input", "length_input"],
    template=f"""
    Please summarize the research paper titled "{paper_input}" with the following
    specifications:
    
    Explanation Style: {style_input}
    Explanation Length: {length_input}
    
    1. Mathematical Details:
       - Include relevant mathematical equations if present in the paper.
       - Explain the mathematical concepts using simple, intuitive code snippets
         where applicable.
    
    2. Analogies:
       - Use relatable analogies to simplify complex ideas.
    
    If certain information is not available in the paper, respond with:
    "Insufficient information available" instead of guessing.
    
    Ensure the summary is clear, accurate, and aligned with the provided
    style and length.
    """,
    validate_template=True
)

prompt = prompt_template.invoke({
    "paper_input": paper_options,
    "style_input": style_input,
    "length_input": length_input
})


if submitted:
    st.write("Summarizing...")

    # Load LLM
    llm = HuggingFacePipeline.from_model_id(
        model_id=MODEL_PATH,
        task="text-generation",
        device_map="auto",
        model_kwargs={"dtype": torch.float16},
        pipeline_kwargs={
            "max_new_tokens": 2048,
            "do_sample": True,
            "temperature": 0.7,
            "top_p": 0.9,
            "return_full_text": False,
        }
    )
    chatmodel = ChatHuggingFace(llm=llm)

    response = chatmodel.invoke(prompt)

    # Show output

    think_match = re.search(
        r"<think>(.*?)</think>",
        response.content,
        re.DOTALL
    )

    if think_match:
        thinking = think_match.group(1).strip()

        with st.expander("🧠 Thinking Process"):
            st.markdown(thinking)

        answer = response.content.replace(think_match.group(0), "").strip()
        st.markdown(answer)

        print(answer)
    else:
        st.markdown(response.content)
        print(response.content)
