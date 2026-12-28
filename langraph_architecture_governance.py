# https://github.com/aws-samples/langgraph-agents-with-amazon-bedrock/blob/main/Lab_1/Lab_1.ipynb

from typing import Annotated, TypedDict
import boto3
import operator

from langchain_aws import ChatBedrockConverse
from langgraph.graph import START, END, StateGraph
from pydantic import BaseModel, Field


from langchain_core.messages import AnyMessage, HumanMessage, SystemMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from typing import Annotated, TypedDict, Literal


bedrock_client = boto3.client("bedrock-runtime", region_name="us-east-1")
llm = ChatBedrockConverse(
    model="us.anthropic.claude-sonnet-5",
    client=bedrock_client
)


# 1. Define structured output for consistent reviews
class ReviewFinding(BaseModel):
    category: str = Field(default="")
    severity: Literal["LOW", "MEDIUM", "HIGH", "CRITICAL"]
    issues: list[str]
    recommendations: list[str]


# 2. Define shared Graph State
class ReviewState(TypedDict):
    architecture_doc: str
    # operator.add merges lists returned by parallel nodes
    findings: Annotated[list[ReviewFinding], operator.add]
    final_report: str
    needs_clarification: bool


structured_llm = llm.with_structured_output(ReviewFinding, method="json_schema")


# 3. Specialist Review Nodes
def security_review(state: ReviewState) -> dict:
    prompt = (
        "Review this system architecture strictly for SECURITY risks "
        "(auth, encryption in transit/at rest, IAM, network exposure). "
        f"Architecture:\n{state['architecture_doc']}"
    )
    res = structured_llm.invoke(prompt)
#    print(res)
    res.category = "Security"
 #   print(res)
    return {"findings": [res]}


def reliability_review(state: ReviewState) -> dict:
    prompt = (
        "Review this system architecture strictly for RELIABILITY & SCALABILITY"
        "(single points of failure, bottlenecks, failover, rate limiting). "
        f"Architecture:\n{state['architecture_doc']}"
    )
    res = structured_llm.invoke(prompt)
#    print(res)
    res.category = "Reliability"
    return {"findings": [res]}


def cost_review(state: ReviewState) -> dict:
    prompt = (
        "Review this system architecture strictly for COST & OPERATIONAL COMPLEXITY"
        "(over-provisioning, egress fees, managed vs self-hosted overhead). "
        f"Architecture:\n{state['architecture_doc']}"
    )
    res = structured_llm.invoke(prompt)
    res.category = "Cost & Ops"
    return {"findings": [res]}


# 4. Synthesizer Node
def synthesize_report(state: ReviewState) -> dict:
    has_critical = any(f.severity == "CRITICAL" for f in state["findings"])
    summary_prompt = (
        "You are a Principal Solutions Architect. Synthesize these specialist findings "
        "into an executive Architecture Review Summary with prioritized action items:\n\n"
        f"{state['findings']}"
    )
    response = llm.invoke(summary_prompt)
    report = response.text if hasattr(response, "text") else str(response.content)
    return {
        "final_report": report,
        "needs_clarification": has_critical,
    }


# 5. Build the Graph
builder = StateGraph(ReviewState)

builder.add_node("security_review", security_review)
builder.add_node("reliability_review", reliability_review)
builder.add_node("cost_review", cost_review)
builder.add_node("synthesize_report", synthesize_report)

# Fan-out from START to run reviews in parallel
builder.add_edge(START, "security_review")
builder.add_edge(START, "reliability_review")
builder.add_edge(START, "cost_review")

# Fan-in to synthesizer
builder.add_edge("security_review", "synthesize_report")
builder.add_edge("reliability_review", "synthesize_report")
builder.add_edge("cost_review", "synthesize_report")

builder.add_edge("synthesize_report", END)

graph = builder.compile()

# 6. Example Run
if __name__ == "__main__":
    sample_design = """
    Users access AWS production from desktop with temporary tokens, the traffic uses internet proxy. 
    """
    result = graph.invoke({"architecture_doc": sample_design, "findings": []})
    print(result["final_report"])
'''
 Public web app hosted on a single EC2 instance talking directly to an RDS Postgres 
    database in a public subnet. User uploads are stored on local EBS volume. 
    No caching layer or WAF configured.

    Users on the desktop use Claude to connect to JIRA and Service Now. The access token are stored locally. There are no safeguards from network
'''    

# ---------------------------------------------------- 
'''
# 1. Define custom graph state
class AgentState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    environment: str


# 2. Define tools
@tool
def get_latency_metrics(service: str) -> str:
    """Fetch p99 latency metrics in milliseconds for a given service."""
    metrics = {"gateway": "42ms", "embedding-worker": "118ms"}
    return metrics.get(service.lower(), "No metrics available")


tools = [get_latency_metrics]

# 3. Initialize Bedrock Converse model with bound tools
bedrock_client = boto3.client("bedrock-runtime", region_name="us-east-1")
llm = ChatBedrockConverse(
    model="us.anthropic.claude-sonnet-5",
    client=bedrock_client,
    temperature=0,
).bind_tools(tools)


# 4. Define nodes
def agent_node(state: AgentState) -> dict:
    sys_msg = SystemMessage(
        content=f"You are monitoring the '{state['environment']}' environment."
    )
    response = llm.invoke([sys_msg, *state["messages"]])
    return {"messages": [response]}


# 5. Assemble and compile the StateGraph
builder = StateGraph(AgentState)
builder.add_node("agent", agent_node)
builder.add_node("tools", ToolNode(tools))

builder.add_edge(START, "agent")
builder.add_conditional_edges("agent", tools_condition)
builder.add_edge("tools", "agent")

graph = builder.compile(checkpointer=MemorySaver())

# 6. Stream or invoke
if __name__ == "__main__":
    config = {"configurable": {"thread_id": "custom-graph-1"}}
    for chunk in graph.stream(
        {
            "messages": [HumanMessage(content="Check p99 latency for gateway.")],
            "environment": "production",
        },
        config=config,
        stream_mode="updates",
    ):
        print(chunk)

'''

'''
# Working code 
import boto3


bedrock_runtime = boto3.client(
    service_name="bedrock-runtime", 
    region_name="us-east-1" 
)

print(bedrock_runtime)
# us.anthropic.claude-fable-5-1
model_id = "us.anthropic.claude-sonnet-5"

response = bedrock_runtime.converse(
    modelId=model_id,
    messages=[{"role": "user", "content": [{"text": "Differenc between Infrastructure and Technology design"}]}],
)
print(response["output"]["message"]["content"][0]["text"])

'''

'''
import operator
from typing import Annotated, TypedDict, Literal
from pydantic import BaseModel, Field
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, START, END

# 1. Define structured output for consistent reviews
class ReviewFinding(BaseModel):
    category: str
    severity: Literal["LOW", "MEDIUM", "HIGH", "CRITICAL"]
    issues: list[str]
    recommendations: list[str]

# 2. Define shared Graph State
class ReviewState(TypedDict):
    architecture_doc: str
    # operator.add merges lists returned by parallel nodes
    findings: Annotated[list[ReviewFinding], operator.add]
    final_report: str
    needs_clarification: bool

llm = ChatOpenAI(model="gpt-4o", temperature=0)
structured_llm = llm.with_structured_output(ReviewFinding)

# 3. Specialist Review Nodes
def security_review(state: ReviewState) -> dict:
    prompt = (
        "Review this system architecture strictly for SECURITY risks "
        "(auth, encryption in transit/at rest, IAM, network exposure). "
        f"Architecture:\n{state['architecture_doc']}"
    )
    res = structured_llm.invoke(prompt)
    res.category = "Security"
    return {"findings": [res]}

def reliability_review(state: ReviewState) -> dict:
    prompt = (
        "Review this system architecture strictly for RELIABILITY & SCALABILITY "
        "(single points of failure, bottlenecks, failover, rate limiting). "
        f"Architecture:\n{state['architecture_doc']}"
    )
    res = structured_llm.invoke(prompt)
    res.category = "Reliability"
    return {"findings": [res]}

def cost_review(state: ReviewState) -> dict:
    prompt = (
        "Review this system architecture strictly for COST & OPERATIONAL COMPLEXITY "
        "(over-provisioning, egress fees, managed vs self-hosted overhead). "
        f"Architecture:\n{state['architecture_doc']}"
    )
    res = structured_llm.invoke(prompt)
    res.category = "Cost & Ops"
    return {"findings": [res]}

# 4. Synthesizer Node
def synthesize_report(state: ReviewState) -> dict:
    has_critical = any(f.severity == "CRITICAL" for f in state["findings"])
    
    summary_prompt = (
        "You are a Principal Solutions Architect. Synthesize these specialist findings "
        "into an executive Architecture Review Summary with prioritized action items:\n\n"
        f"{state['findings']}"
    )
    report = llm.invoke(summary_prompt).content
    return {
        "final_report": report,
        "needs_clarification": has_critical,
    }

# 5. Build the Graph
builder = StateGraph(ReviewState)

builder.add_node("security_review", security_review)
builder.add_node("reliability_review", reliability_review)
builder.add_node("cost_review", cost_review)
builder.add_node("synthesize_report", synthesize_report)

# Fan-out from START to run reviews in parallel
builder.add_edge(START, "security_review")
builder.add_edge(START, "reliability_review")
builder.add_edge(START, "cost_review")

# Fan-in to synthesizer
builder.add_edge("security_review", "synthesize_report")
builder.add_edge("reliability_review", "synthesize_report")
builder.add_edge("cost_review", "synthesize_report")

builder.add_edge("synthesize_report", END)

graph = builder.compile()

# 6. Example Run
if __name__ == "__main__":
    sample_design = """
    Public web app hosted on a single EC2 instance talking directly to an RDS Postgres 
    database in a public subnet. User uploads are stored on local EBS volume. 
    No caching layer or WAF configured.
    """
    result = graph.invoke({"architecture_doc": sample_design, "findings": []})
    print(result["final_report"])
'''