from langchain_core.prompts import ChatPromptTemplate

chat_template = ChatPromptTemplate([
    ('system','You are a help full {domain} expert'),
    ('human','Explain in simple terms, what is {topic}')
])

prompt =  chat_template.invoke({
    'domain': 'Python developer',
    'topic': 'Object Oriented Programming in Python',
})

print(prompt)