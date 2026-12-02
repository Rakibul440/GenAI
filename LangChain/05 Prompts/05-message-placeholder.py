from langchain_core.prompts import ChatPromptTemplate,MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage

# create chat prompt

chat_template = ChatPromptTemplate([
    ("system","You are a helpful customer support agent."),
    # Dynamically insert previous conversation messages
    MessagesPlaceholder(variable_name="chat_history"),
    ("human","{query}"),
])

# Create Previous Conversation  history
chat_history = [

    HumanMessage(
        content="I want to request a refund for my order #12345."
    ),

    AIMessage(
        content="Sure! Your refund request has been initiated."
    ),

    HumanMessage(
        content="How many days will it take?"
    ),

    AIMessage(
        content="It usually takes 3-5 business days."
    )
]

prompt = chat_template.invoke({
    # Previous conversation
    "chat_history":chat_history,
    # New Question of user
    "query":"Can I track my refund?",
})

# Display prompt

print(prompt)
