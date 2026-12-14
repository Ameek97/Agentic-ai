from dotenv import load_dotenv

from langgraph.graph import StateGraph, MessagesState, START, END
from typing import TypedDict,Literal
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel


# Load environment variables from .env
load_dotenv()


class ReviewState(TypedDict):
    review:str
    sentiment: Literal["positive","negative"]
    diagnosis:str
    response: str 
    tone: str
    issue_type: str
    urgency:str

class diagnosis_format(BaseModel):
    sentiment: Literal["positive", "negative"]

class review_format(BaseModel):
    tone: str
    issue_type: str 
    urgency: str

llm = ChatGoogleGenerativeAI(
                                  model="gemini-3.8-flash",
                                  max_tokens=None,
                                  timeout=None,
                                  max_retries=2,)

structured_llm1 = llm.with_structured_output(diagnosis_format)
structured_llm2 = llm.with_structured_output(review_format)

def run_diagnosis(state:ReviewState):
    output = structured_llm1.invoke(f"review the following text and provide a sentiment analysis and diagnosis: {state['review']}")

    return {"sentiment":output.sentiment}

def run_diagnosis2(state:ReviewState):
    output = structured_llm2.invoke(f"review the following text and provide tone, urgency and issue_type : {state['review']}")    

    return {"urgency": output.urgency,
            "tone": output.tone,
            "issue_type": output.issue_type}

def positive_review(state: ReviewState):
    return  { "response": "positive"}

def negative_review(state:ReviewState):
    return { "response": "negative"}

def route_review(state: ReviewState) -> Literal["positive_review", "run_diagnosis2"]:
    if state["sentiment"] == "positive":
        return "positive_review"
    return "run_diagnosis2"

graph = StateGraph(ReviewState)
graph.add_node("run_diagnosis", run_diagnosis)
graph.add_node("positive_review",positive_review)
graph.add_node("run_diagnosis2",run_diagnosis2)
graph.add_node("negative_review",negative_review)

graph.add_edge(START, "run_diagnosis")
graph.add_conditional_edges("run_diagnosis", route_review)
graph.add_edge("run_diagnosis2", "negative_review")
graph.add_edge("positive_review", END)
graph.add_edge("negative_review", END)

app = graph.compile()

initial_state = {
    "review": "what the actual fuck is this, how on this earth can one produce such a shitty product"
}

print("the process has started ")
final_state = app.invoke(initial_state)

print("Final State:", final_state)