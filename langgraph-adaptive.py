from typing import Annotated, TypedDict
from langchain_aws import ChatAnthropicBedrock
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
import boto3

bedrock_client = boto3.client("bedrock-runtime", region_name="us-east-1")


# Initialize Bedrock Converse model with bound tools
llm = ChatAnthropicBedrock(
    model="global.anthropic.claude-sonnet-5-5",
    client=bedrock_client,
    max_tokens=16000,
    thinking={"type": "adaptive", "display": "summarized"},
    output_config={"effort": "high"},
)


# 1. Tools
@tool
def search_docs(query: str) -> str:
    """Search internal docs or research notes for evidence."""
    return f"[Evidence for '{query}']: Sample verified fact."


@tool
def calculate_metric(expression: str) -> str:
    """Evaluate a simple numeric expression safely."""
    allowed = set("0123456789+-*/(). ")
    if not all(ch in allowed for ch in expression):
        return "Error: invalid characters in expression."
    try:
        return str(eval(expression, {"__builtins__": {}}, {}))
    except Exception as exc:
        return f"Error: {exc}"

TOOLS = [search_docs, calculate_metric]

# 2. Configure Sonnet 5.5 via ChatAnthropicBedrock (no temperature/top_p/top_k)
reasoner_llm = ChatAnthropicBedrock(
    model="global.anthropic.claude-sonnet-5-5",
    region_name="us-west-2",
    max_tokens=16000,
    thinking={"type": "adaptive", "display": "summarized"},
    output_config={
        "effort": "high",
        # Optional graceful loop cap (min 20,000 tokens on Sonnet 5.5)
        "task_budget": {"type": "tokens", "total": 40000},
    },
    betas=[
        "compact-2026-01-12",
        "task-budgets-2026-03-13",
    ],
    context_management={
        "edits": [{"type": "compact_20260112"}],
    },
).bind_tools(TOOLS, strict=True)

verifier_llm = ChatAnthropicBedrock(
    model="global.anthropic.claude-sonnet-5-5",
    region_name="us-west-2",
    max_tokens=2048,
    thinking={"type": "between_tools"},
    output_config={"effort": "low"},
)

# 3. Native Anthropic cache_control (NOT Bedrock Converse's cachePoint)
SYSTEM_PROMPT = SystemMessage(
    content=[
        {
            "type": "text",
            "text": (
                "You are a deep reasoning analyst. Break down the problem, gather "
                "evidence with tools, check calculations, and verify assumptions "
                "before delivering a concise final answer."
            ),
            "cache_control": {"type": "ephemeral"},
        }
    ]
)

def extract_text(msg: AnyMessage) -> str:
    if isinstance(msg.content, str):
        return msg.content
    return "".join(
        b.get("text", "") for b in msg.content if isinstance(b, dict) and b.get("type") == "text"
    )

def extract_thinking(msg: AnyMessage) -> list[str]:
    if not isinstance(msg.content, list):
        return []
    return [
        b.get("thinking", "")
        for b in msg.content
        if isinstance(b, dict) and b.get("type") == "thinking"
    ]

# 4. Graph state
class ReasoningState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    steps: int
    max_steps: int
    refused: bool
    verified: bool
    reasoning_log: list[str]

# 5. Nodes
def agent_node(state: ReasoningState):
    # Keep full AIMessage history intact (thinking + compaction + tool_use blocks)
    response = reasoner_llm.invoke([SYSTEM_PROMPT, *state["messages"]])

    stop_reason = (response.response_metadata or {}).get("stop_reason", "")
    refused = stop_reason == "refusal"

    logs = list(state.get("reasoning_log", []))
    logs.extend(s for s in extract_thinking(response) if s)

    return {
        "messages": [response],
        "steps": state.get("steps", 0) + 1,
        "refused": refused,
        "reasoning_log": logs,
    }

def verify_node(state: ReasoningState):
    candidate = extract_text(state["messages"][-1])
    check = verifier_llm.invoke([
        SystemMessage(
            content=(
                "Audit the proposed answer against the prompt and tool evidence. "
                "Reply ONLY 'VERIFIED' if supported and complete, or 'REVISE: ' "
                "followed by the exact gap to fix."
            )
        ),
        HumanMessage(content=f"Candidate answer:\n{candidate}"),
    ])
    verdict = extract_text(check).strip()
    if verdict.upper().startswith("VERIFIED"):
        return {"verified": True}
    return {
        "verified": False,
        "messages": [HumanMessage(content=f"Verification failed. {verdict}")],
    }

# 6. Routing
def route_after_agent(state: ReasoningState):
    if state.get("refused") or state["steps"] >= state["max_steps"]:
        return END
    last = state["messages"][-1]
    if isinstance(last, AIMessage) and last.tool_calls:
        return "tools"
    return "verify"

def route_after_verify(state: ReasoningState):
    if state.get("verified") or state["steps"] >= state["max_steps"]:
        return END
    return "agent"

# 7. Compile graph
builder = StateGraph(ReasoningState)
builder.add_node("agent", agent_node)
builder.add_node("tools", ToolNode(TOOLS))
builder.add_node("verify", verify_node)

builder.add_edge(START, "agent")
builder.add_conditional_edges("agent", route_after_agent, {"tools": "tools", "verify": "verify", END: END})
builder.add_edge("tools", "agent")
builder.add_conditional_edges("verify", route_after_verify, {"agent": "agent", END: END})

graph = builder.compile(checkpointer=MemorySaver())

if __name__ == "__main__":
    config = {"configurable": {"thread_id": "anthropic-bedrock-1"}}
    result = graph.invoke(
        {
            "messages": [
                HumanMessage(
                    content="Compare a 15% efficiency gain on $120,000 vs cutting 10% overhead on $160,000."
                )
            ],
            "steps": 0,
            "max_steps": 6,
            "refused": False,
            "verified": False,
            "reasoning_log": [],
        },
        config=config,
    )
    print(extract_text(result["messages"][-1]))
    print(f"\nSteps: {result['steps']} | Verified: {result['verified']} | Refused: {result['refused']}")