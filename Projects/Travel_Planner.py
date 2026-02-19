import os
import sys
from typing import TypedDict, Annotated, List

# LangGraph / LangChain imports
from langgraph.graph import StateGraph, END
from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables.graph import MermaidDrawMethod

# UI
from IPython.display import display, Image
import gradio as gr
import streamlit as st

# Groq LLM (same library used in notebook)
from langchain_groq import ChatGroq


class PlannerState(TypedDict):
    messages: Annotated[List[HumanMessage | AIMessage], "The messages in the conversation"]
    city: str
    interests: List[str]
    itinerary: str


# Initialize the LLM. Prefer an environment variable for the API key.
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
if not GROQ_API_KEY:
    # Fallback: if you want to use the embedded key from the notebook, place it here.
    # It's recommended to set GROQ_API_KEY in your environment instead of hardcoding.
    GROQ_API_KEY = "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"

llm = ChatGroq(
    temperature=0,
    api_key=GROQ_API_KEY,
    model_name="llama-3.3-70b-versatile",
)


itinerary_prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful travel assistant. Create a day trip itinerary for {city} based on the user's interests: {interests}. Provide a brief bulleted itinerary."),
    ("human", "Create an itinerary for my day trip."),
])


# Agent functions

def input_city(state: PlannerState) -> PlannerState:
    user_message = input("Enter the city you want to visit: ")
    return {
        **state,
        "city": user_message,
        "messages": state["messages"] + [HumanMessage(content=user_message)],
    }


def input_interests(state: PlannerState) -> PlannerState:
    user_message = input(f"Enter your interests for the trip to {state['city']} (comma-separated): ")
    return {
        **state,
        "interests": [interest.strip() for interest in user_message.split(",")],
        "messages": state["messages"] + [HumanMessage(content=user_message)],
    }


def create_itinerary(state: PlannerState) -> PlannerState:
    city = state.get("city", "")
    interests = state.get("interests", [])
    print(f"Creating an itinerary for {city} based on the interests: {', '.join(interests)}")
    prompt = itinerary_prompt.format(city=city, interests=", ".join(interests))
    response = llm.invoke(prompt)
    print("Here is your itinerary:\n", response.content)
    return {
        **state,
        "messages": state["messages"] + [AIMessage(content=response.content)],
        "itinerary": response.content,
    }


# Build the LangGraph workflow (same as notebook)
workflow = StateGraph(PlannerState)
workflow.add_node("Input City", input_city)
workflow.add_node("Input Interests", input_interests)
workflow.add_node("Create Itinerary", create_itinerary)
workflow.set_entry_point("Input City")
workflow.add_edge("Input City", "Input Interests")
workflow.add_edge("Input Interests", "Create Itinerary")
workflow.add_edge("Create Itinerary", END)
app = workflow.compile()


# Optional: function that streams through the graph given a text request
def travel_planner_stream_request(user_request: str):
    print(f"Initial Request: {user_request}\n")
    state: PlannerState = {
        "messages": [HumanMessage(content=user_request)],
        "city": "",
        "interests": [],
        "itinerary": "",
    }
    for output in app.stream(state):
        # streaming side-effects handled by the graph nodes (print statements)
        pass


# Main travel_planner used by Gradio/Streamlit
def travel_planner(city: str, interests: str) -> str:
    # Initialize the planner state
    state: PlannerState = {
        "messages": [HumanMessage(content=f"Plan a trip to {city} with interests {interests}")],
        "city": city,
        "interests": [i.strip() for i in interests.split(",") if i.strip()],
        "itinerary": "",
    }

    # Generate the itinerary
    state = create_itinerary(state)

    return state.get("itinerary", "No itinerary generated.")


# Build the Gradio interface (as in the notebook)
def build_gradio():
    interface = gr.Interface(
        fn=travel_planner,
        theme="Yntec/HaleyCH_Theme_Orange_Green",
        inputs=[
            gr.Textbox(label="Enter the city for your trip", placeholder="e.g., Mumbai, Pune, Darjeeling"),
            gr.Textbox(label="Enter your interests (comma-separated)", placeholder="e.g., museums, food, photography"),
        ],
        outputs=gr.Markdown(label="Generated Itinerary"),
        title="🌍 Travel Itinerary Planner",
        description="Enter your travel preferences to get a personalized itinerary.",
    )
    return interface


# Build the Streamlit UI (as in the notebook)
def run_streamlit_app():
    st.set_page_config(page_title="AI Travel Planner", page_icon="🌍", layout="centered")
    st.title("🌍 AI Travel Itinerary Planner")
    st.write("Plan your personalized day trip itinerary using **Groq + LangGraph + Llama 3.3** 🦙")

    city = st.text_input("🏙️ Enter the city for your trip:", placeholder="e.g., Mumbai, Paris, Darjeeling")
    interests = st.text_input("🎯 Enter your interests (comma-separated):", placeholder="e.g., museums, food, photography")

    if st.button("✨ Generate Itinerary"):
        if not city or not interests:
            st.warning("Please enter both city and interests.")
        else:
            with st.spinner("Creating your itinerary... ⏳"):
                try:
                    state: PlannerState = {
                        "messages": [HumanMessage(content=f"Plan a trip to {city} with interests {interests}")],
                        "city": city,
                        "interests": [i.strip() for i in interests.split(",") if i.strip()],
                        "itinerary": "",
                    }
                    state = create_itinerary(state)
                    itinerary_text = state.get("itinerary") or "No itinerary generated."
                    st.subheader(f"🗓️ Your Itinerary for {city}")
                    st.markdown(itinerary_text)
                except Exception as e:
                    st.error(f"❌ Error: {e}")

    st.markdown("---")
    st.caption("Built with ❤️ using Streamlit, LangGraph, and Groq’s Llama 3.3 model.")


if __name__ == "__main__":
    # If invoked directly, allow running either gradio or streamlit via CLI argument.
    # Examples:
    #  python Projects\Travel_Planner.py gradio
    #  python Projects\Travel_Planner.py streamlit
    mode = sys.argv[1].lower() if len(sys.argv) > 1 else ""
    if mode == "gradio":
        iface = build_gradio()
        iface.launch(share=True)
    elif mode == "streamlit":
        # When running as a script, to run streamlit you typically run: streamlit run Projects/Travel_Planner.py
        # But we support an inline run for convenience (still recommended to use `streamlit run` externally).
        run_streamlit_app()
    else:
        print("No mode selected. To run the app use: 'python Projects\\Travel_Planner.py gradio' or run with Streamlit: 'streamlit run Projects\\Travel_Planner.py'")
