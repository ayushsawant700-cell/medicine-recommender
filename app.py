# app.py
import os
import traceback
import asyncio
import streamlit as st
from dotenv import load_dotenv

from google.adk.agents import LlmAgent
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
import google.genai as genai
from google.genai import types

# --- Load env ---
load_dotenv()

# --- Constants ---
MODEL = "gemini-2.0-flash"
APP_NAME = "medrec_app"
USER_ID = "user_123"
SESSION_ID = "session_123"

# --- Agent ---
agent = LlmAgent(
    name="medicine_agent",
    model=MODEL,
    description="Provides prognosis and medicine suggestions.",
    instruction="""
You are a medical support agent.
When user gives symptoms:
1) Summarize symptoms.
2) Suggest possible prognosis.
3) Recommend common medicines (name, purpose, typical dosage).
4) Provide safety instructions and disclaimer.
Keep answers short and conversational.
"""
)

# --- Session + Runner ---
session_service = InMemorySessionService()


# --- Async helper function ---
async def get_medicine_response(prompt: str) -> str:
    """Handles session creation, runs agent, returns final response text."""
    try:
        # ensure session exists
        await session_service.create_session(
            app_name=APP_NAME, user_id=USER_ID, session_id=SESSION_ID
        )

        runner = Runner(agent=agent, app_name=APP_NAME, session_service=session_service)

        # wrap user input
        content = types.Content(role="user", parts=[types.Part(text=prompt)])

        # run agent async
        final_text = None
        async for event in runner.run_async(
            user_id=USER_ID,
            session_id=SESSION_ID,
            new_message=content,
        ):
            if event.is_final_response():
                    
                final_text = event.content.parts[0].text.strip()

        return final_text or "❌ No final response received."
    except Exception as e:
        return f"⚠️ Agent invocation failed:\n```\n{traceback.format_exc()}\n```"


# --- UI Config ---
st.set_page_config(page_title="Medicine Recommender (ADK+Gemini)", layout="wide")
st.title("💊 Medicine Recommender (PoC)")
st.warning("⚠️ Demo only. Not medical advice. Always consult a licensed professional.")

# --- Session Messages ---
if "messages" not in st.session_state:
    st.session_state["messages"] = []

# --- Display History ---
for msg in st.session_state["messages"]:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# --- Chat Input ---
if prompt := st.chat_input("Describe your symptoms..."):
    # save user msg
    st.session_state["messages"].append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # run async agent
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            response = asyncio.run(get_medicine_response(prompt))
            st.markdown(response)
            st.session_state["messages"].append({"role": "assistant", "content": response})
