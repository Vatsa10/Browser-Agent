import streamlit as st
from langchain_ollama import ChatOllama
from browser_use import Agent
import asyncio
import os
from playwright.async_api import async_playwright

# Initialize Streamlit interface
def init_streamlit():
    st.set_page_config(page_title="Open Source Browser Agent 🔥", layout="wide")
    st.title("Open Source Operator using Browser Use 🔥")
    st.markdown("Enter your task description below:")

async def run_search(task_description: str) -> str:
    """Execute the browser task using Ollama - matching the working configuration"""
    try:
        # Initialize the agent with exact same configuration as working example
        agent = Agent(
            task=task_description,
            llm=ChatOllama(
                model='qwen2.5:7b-instruct-q4_K_M',
                num_ctx=8000,
            ),
            max_actions_per_step=1,
            tool_call_in_content=False,
        )
        
        # Run the agent
        result = await agent.run()
        return result.final_result() if result else "Task completed but no result returned"
    except Exception as e:
        return f"Error during execution: {str(e)}"

def main():
    init_streamlit()
    
    # Task description input
    task_description = st.text_area(
        label="Task Input",
        height=200,
        placeholder="Enter your task description here...",
        key="task_input"
    )
    
    # Run button
    if st.button("Run Task", type="primary"):
        if task_description:
            with st.spinner("Executing task..."):
                try:
                    # Run the async task
                    result = asyncio.run(run_search(task_description))
                    
                    # Display results
                    st.subheader("Output:")
                    st.text_area(
                        label="Result Output",
                        value=result,
                        height=300,
                        disabled=True,
                        key="result_output"
                    )
                except Exception as e:
                    st.error(f"An error occurred: {str(e)}")
        else:
            st.warning("Please enter a task description first.")

if __name__ == "__main__":
    # Ensure we're using the proactor event loop on Windows
    if os.name == 'nt':  # Windows
        asyncio.set_event_loop_policy(asyncio.WindowsProactorEventLoopPolicy())
    
    main()