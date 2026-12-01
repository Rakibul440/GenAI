import streamlit as st

st.set_page_config(page_title="Task Master",page_icon="✓")
st.title("✓ My Task Master")
st.write("Add your task below and tick them off when done.")

name = st.text_input("What needs to be done?")

if st.button("Add"):
    st.write("You typed: ", name)
    
# Memory with session_state

if "tasks" not in st.session_state:
    st.session_state["tasks"] = []
if "next_id" not in st.session_state:
    st.session_state["next_id"] = 1
    

# Add tasks using form

def add_task(task):
    st.session_state["tasks"].append(
        {
            "id" : st.session_state["next_id"],
            "task" : task,
            "done" : False 
        }
    )
    
    st.session_state["next_id"] += 1
    

# -- form

with st.form("add_form",clear_on_submit=True):
    new_task = st.text_input("What needs to be done? ",placeholder="e.g. Learn DSA")
    submitted = st.form_submit_button("➕ Add Task")
    
if submitted :
    if new_task.strip():
        add_task(new_task.strip())
        print(st.session_state["tasks"])
    else :
        st.warning("Please type something first!")
        
# Show task with subheader

st.subheader("❁ Your Tasks ❁")

if not st.session_state["tasks"]:
    st.info("No task found. Please add your task!")

for task in st.session_state["tasks"]:
    st.checkbox(task["task"],value=task["done"])
