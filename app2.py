import streamlit as st
from langchain_ollama import ChatOllama
from browser_use import Agent
import asyncio
import os
from playwright.async_api import async_playwright
import base64
from io import BytesIO
import time

def init_streamlit():
    st.set_page_config(page_title="Open Source Browser Agent 🔥", layout="wide")
    st.title("Open Source Operator using Browser Use 🔥")
    st.markdown("Enter your task description below:")

class StreamlitDisplayAgent(Agent):
    """Extended Agent class that captures and displays browser actions"""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.screenshot_placeholder = st.empty()
        self.status_placeholder = st.empty()

    async def before_action(self, action_name: str, *args, **kwargs):
        """Display status before each action"""
        self.status_placeholder.info(f"Executing: {action_name}")
        
        try:
            # Capture screenshot if page is available
            if hasattr(self, 'page') and self.page:
                screenshot_bytes = await self.page.screenshot()
                # Convert to base64
                img_base64 = base64.b64encode(screenshot_bytes).decode()
                # Display in Streamlit
                self.screenshot_placeholder.image(
                    screenshot_bytes,
                    caption=f"Current browser state: {action_name}",
                    use_column_width=True
                )
        except Exception as e:
            st.warning(f"Couldn't capture screenshot: {str(e)}")

async def run_search(task_description: str) -> str:
    """Execute the browser task using Ollama with visual feedback"""
    try:
        # Initialize the agent with Streamlit display capabilities
        agent = StreamlitDisplayAgent(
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
    
    # Create two columns
    col1, col2 = st.columns([1, 1])
    
    with col1:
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
                try:
                    # Clear any previous output
                    if 'output' in st.session_state:
                        del st.session_state.output
                    
                    with st.spinner("Executing task..."):
                        # Run the async task
                        result = asyncio.run(run_search(task_description))
                        
                        # Store result in session state
                        st.session_state.output = result
                except Exception as e:
                    st.error(f"An error occurred: {str(e)}")
            else:
                st.warning("Please enter a task description first.")
    
    with col2:
        # Display results if available
        if 'output' in st.session_state:
            st.subheader("Output:")
            st.text_area(
                label="Result Output",
                value=st.session_state.output,
                height=300,
                disabled=True,
                key="result_output"
            )

if __name__ == "__main__":
    # Ensure we're using the proactor event loop on Windows
    if os.name == 'nt':
        asyncio.set_event_loop_policy(asyncio.WindowsProactorEventLoopPolicy())
    
    main()