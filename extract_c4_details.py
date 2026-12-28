# https://github.com/aws-samples/langgraph-agents-with-amazon-bedrock/blob/main/Lab_1/Lab_1.ipynb

import base64
from typing import List, TypedDict
from pydantic import BaseModel, Field
from langchain_aws import ChatBedrockConverse
from langchain_core.messages import HumanMessage
from langgraph.graph import StateGraph, START, END
import boto3

bedrock_client = boto3.client("bedrock-runtime", region_name="us-east-1")
llm = ChatBedrockConverse(
    model="us.anthropic.claude-sonnet-5",
    client=bedrock_client
)


# 1. Define Structured Output Schema
class C4Element(BaseModel):
    name: str = Field(description="Name of the system, container, or component")
    element_type: str = Field(description="Person, Software System, Container, Component, or Database")
    technology: str = Field(description="Tech stack noted in brackets, e.g., [React], [PostgreSQL], or 'Unknown'")
    description: str = Field(description="Brief responsibility of this element")


class C4Relationship(BaseModel):
    source: str = Field(description="Origin element name")
    target: str = Field(description="Destination element name")
    action: str = Field(description="Label on the arrow, e.g., 'Reads/writes to'")
    protocol: str = Field(description="Protocol or tech in brackets, e.g., [JSON/HTTPS], [gRPC]")


class C4Architecture(BaseModel):
    diagram_level: str = Field(description="Context, Container, Component, or Code")
    elements: List[C4Element]
    relationships: List[C4Relationship]

# 2. Define LangGraph State
class GraphState(TypedDict):
    image_path: str
    extracted_data: C4Architecture
    architectural_summary: str

# 3. Initialize Bedrock Claude 3.5 Sonnet


# 4. Node 1: Extract Elements & Flows from Image
def extract_diagram_details(state: GraphState):
    with open(state["image_path"], "rb") as img_file:
        image_base64 = base64.b64encode(img_file.read()).decode("utf-8")

    structured_llm = llm.with_structured_output(C4Architecture)
    message = HumanMessage(
        content=[
            {
                "type": "text",
                "text": "Analyze this C4 architecture diagram. Extract every box/cylinder as an element and every arrow as a relationship. Be exact with labels and bracketed technologies."
            },
            {
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": "image/png",  # Change to image/jpeg if needed
                    "data": image_base64,
                },
            },
        ]
    )
    
    result = structured_llm.invoke([message])
    return {"extracted_data": result}


# 5. Node 2: Analyze & Summarize (Optional downstream logic)
def analyze_architecture(state: GraphState):
    arch_json = state["extracted_data"].model_dump_json(indent=2)
    
    prompt = f"""
    Based on this extracted C4 diagram data:
    {arch_json}
    Provide:
    1. A concise summary of the end-to-end data flow.
    2. Any potential single points of failure or missing security boundaries.
    """
    response = llm.invoke(prompt)
    return {"architectural_summary": response.content}


# 6. Build and Compile Graph
builder = StateGraph(GraphState)
builder.add_node("extract", extract_diagram_details)
builder.add_node("analyze", analyze_architecture)

builder.add_edge(START, "extract")
builder.add_edge("extract", "analyze")
builder.add_edge("analyze", END)

graph = builder.compile()

# 7. Run the Workflow
if __name__ == "__main__":
    output = graph.invoke({"image_path": "c4_container_mocroservices.png"})
    
    print("=== EXTRACTED ELEMENTS ===")
    for el in output["extracted_data"].elements:
        print(f"- {el.name} ({el.element_type}) [{el.technology}]")
        
    print("\n=== SUMMARY & REVIEW ===")
    print(output["architectural_summary"])


