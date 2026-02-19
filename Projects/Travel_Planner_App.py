import streamlit as st

# Page setup
st.set_page_config(page_title="🌍 AI Travel Planner", page_icon="🧳", layout="centered")

st.title("🌍 AI Travel Planner")
st.write("Plan your perfect day trip with AI using Groq + LangGraph + Llama 3.3 🦙")

city = st.text_input("Enter the city for your trip", placeholder="e.g., Mumbai, Paris, Darjeeling")
interests = st.text_input("Enter your interests (comma-separated)", placeholder="e.g., museums, food, nature")

if st.button("Generate Itinerary"):
    from langchain_core.messages import HumanMessage

    state = {
        "messages": [HumanMessage(content=f"Plan a trip to {city} with interests {interests}")],
        "city":  city,
        "interests": [i.strip() for i in interests.split(",")],
        "itinerary": ""
    }

    # Import your existing create_itinerary function
    from Travel_Planner import create_itinerary  # <--- replace with your module name if needed

    state = create_itinerary(state)
    st.subheader("🗓️ Your AI-Generated Itinerary:")
    st.markdown(state["itinerary"])
