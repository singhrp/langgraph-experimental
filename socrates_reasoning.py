# https://adam-analytics.com/systems/the-examined-system-socratic-inquiry-for-architecture-review/

from typing import Annotated, TypedDict

import boto3
from langchain_aws import ChatBedrockConverse
import operator
from typing import Annotated, Literal, TypedDict
from pydantic import BaseModel, Field
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph


# Initialize Bedrock Converse model with bound tools
bedrock_client = boto3.client("bedrock-runtime", region_name="us-east-1")
llm = ChatBedrockConverse(
    model="us.anthropic.claude-sonnet-5",
    client=bedrock_client
)


# 1. Define the Graph State
class SocraticState(TypedDict):
    topic: str
    messages: Annotated[list[BaseMessage], operator.add]
    mastery_achieved: bool
    turn_count: int


# 2. Define Structured Output for the Evaluator
class Assessment(BaseModel):
    understanding_level: Literal["none", "partial", "complete"] = Field(
        description="How well the user has grasped the core concept based on their last reply."
    )
    reasoning: str = Field(
        description="Brief internal note on what misconception remains or what was understood."
    )
    next_socratic_question: str = Field(
        description="A single, thought-provoking question to guide the user to the next step. "
        "Do NOT give away the answer. If understanding is 'complete', provide a brief congratulatory wrap-up."
    )


# 3. Access to LLM
structured_llm = llm.with_structured_output(Assessment)


# 5. Define Graph Nodes
def socratic_tutor_node(state: SocraticState):
    """Evaluates the conversation and generates the next Socratic question."""
    topic = state["topic"]
    turn_count = state.get("turn_count", 0)

    system_prompt = SystemMessage(
        content=(
            f"You are a Socratic tutor helping a student understand: '{topic}'.\n"
            "Rules:\n"
            "1. NEVER explain the concept directly or give the final answer.\n"
            "2. Ask ONE short, probing question at a time based on the student's previous answer.\n"
            "3. Expose contradictions or guide them from first principles.\n"
            "4. Only mark understanding_level as 'complete' when the student accurately articulates the core concept in their own words."
        )
    )

    # Invoke Bedrock with conversation history
    response: Assessment = structured_llm.invoke([system_prompt] + state["messages"])

    is_complete = response.understanding_level == "complete" or turn_count >= 10

    return {
        "messages": [AIMessage(content=response.next_socratic_question)],
        "mastery_achieved": is_complete,
        "turn_count": turn_count + 1,
    }


def human_input_node(state: SocraticState):
    """Placeholder node where execution pauses for user input."""
    pass


# 5. Define Conditional Routing
def route_conversation(state: SocraticState) -> Literal["human_input", "__end__"]:
    if state.get("mastery_achieved"):
        return END
    return "human_input"


# 6. Build and Compile the Graph
builder = StateGraph(SocraticState)

builder.add_node("tutor", socratic_tutor_node)
builder.add_node("human_input", human_input_node)

builder.add_edge(START, "tutor")
builder.add_conditional_edges(
    "tutor",
    route_conversation,
    {
        "human_input": "human_input",
        END: END,
    },
)
builder.add_edge("human_input", "tutor")

# MemorySaver + interrupt_before allows pausing for real user input between turns
memory = MemorySaver()
graph = builder.compile(checkpointer=memory, interrupt_before=["human_input"])


# 7. Example Interactive Runner
if __name__ == "__main__":
    config = {"configurable": {"thread_id": "socratic-session-1"}}
    topic = "When you state 'real-time' or 'high availability,' what exact p99 latency and RTO/RPO numbers define failure?"
#    topic = "I want to query 1 TB data in AWS S3, How do I compare it between services as EMR, SageMaker and SaaS Databricks,  Access, Cost and security are important"

    # Kick off the first question
    initial_state = {
        "topic": topic,
        "messages": [HumanMessage(content=f"I want to understand: {topic}")],
        "mastery_achieved": False,
        "turn_count": 0,
    }

    for event in graph.stream(initial_state, config, stream_mode="values"):
        if "messages" in event and isinstance(event["messages"][-1], AIMessage):
            print(f"\nTutor: {event['messages'][-1].content}")

    # Loop until mastery_achieved is True
    while True:
        snapshot = graph.get_state(config)
        if not snapshot.next:  # Graph reached END
            break

        user_reply = input("\nYou: ")
        # Inject the user's answer into state and resume
        graph.update_state(config, {"messages": [HumanMessage(content=user_reply)]})

        for event in graph.stream(None, config, stream_mode="values"):
            if "messages" in event and isinstance(event["messages"][-1], AIMessage):
                print(f"\nTutor: {event['messages'][-1].content}")