# https://github.com/aws-samples/langgraph-agents-with-amazon-bedrock/blob/main/Lab_1/Lab_1.ipynb

import operator
import boto3
from typing import Annotated, List, Optional, TypedDict
from pydantic import BaseModel, Field
from langchain_aws import ChatBedrockConverse
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph

# 1. Initialize Bedrock Converse model with bound tools
bedrock_client = boto3.client("bedrock-runtime", region_name="us-east-1")
llm = ChatBedrockConverse(
    model="us.anthropic.claude-sonnet-5",
    client=bedrock_client,
)


# ---------------------------------------------------------
# 1. Structured Schemas for Thought Generation & Evaluation
# ---------------------------------------------------------
class ArchitectureThought(BaseModel):
    id: str = Field(description="Short identifier, e.g., 'branch_1'")
    pattern_name: str = Field(description="Core architectural pattern proposed")
    components: List[str] = Field(description="Key AWS/system components and data flow")
    trade_offs: str = Field(description="Key risks, latency, or cost trade-offs")


class ThoughtExpansion(BaseModel):
    branches: List[ArchitectureThought] = Field(description="2 to 3 distinct architectural approaches or refinements", default="")


class ThoughtEvaluation(BaseModel):
    branch_id: str
    score: float = Field(description="Score from 0.0 to 10.0 against requirements")
    rationale: str = Field(description="Critique of scalability, cost, and constraints")
    viable: bool = Field(description="True if this branch should survive pruning")


class BatchEvaluation(BaseModel):
    evaluations: List[ThoughtEvaluation] = Field(description="Approaches and ideas", default="")


# ---------------------------------------------------------
# 2. LangGraph State Definition
# ---------------------------------------------------------
class ToTState(TypedDict):
    problem_statement: str
    constraints: str
    max_depth: int
    current_depth: int
    active_branches: List[ArchitectureThought]
    evaluations: List[ThoughtEvaluation]
    history: Annotated[List[str], operator.add]
    final_architecture: Optional[str]


# ---------------------------------------------------------
# 3. Initialize Amazon Bedrock Model
# ---------------------------------------------------------
# Uses Bedrock Converse API; works with Claude 3.5 / 3.7 / 4+ inference profiles

'''
evaluator_llm = ChatBedrockConverse(
    model="us.anthropic.claude-sonnet-5",
    region_name="us-east-1",
    max_tokens=4096,
)
'''

# ---------------------------------------------------------
# 4. Graph Nodes (Expand -> Evaluate -> Prune -> Synthesize)
# ---------------------------------------------------------
def expand_thoughts(state: ToTState) -> dict:
    """Generates initial candidate architectures or deepens surviving branches."""
    depth = state["current_depth"]
    generator = llm.with_structured_output(ThoughtExpansion)

    if depth == 0:
        prompt = (
            f"Propose 3 fundamentally different software architecture approaches for:\n"
            f"Problem: {state['problem_statement']}\n"
            f"Constraints: {state['constraints']}\n"
            f"Ensure each branch explores a distinct paradigm (e.g., event-driven, "
            f"serverless microservices, monolithic/modular monolith, etc.)."
        )
    else:
        surviving = "\n".join(
            f"- [{b.id}] {b.pattern_name}: {', '.join(b.components)} (Trade-offs: {b.trade_offs})"
            for b in state["active_branches"]
        )
        prompt = (
            f"Deepen and refine these surviving architectural branches (Depth {depth + 1}):\n"
            f"{surviving}\n\n"
            f"For each surviving branch, add concrete details on data partitioning, "
            f"failure recovery, security boundaries, and bottleneck mitigation under:\n"
            f"Constraints: {state['constraints']}"
        )

    result: ThoughtExpansion = generator.invoke([
        SystemMessage(content="You are a Principal Cloud & Distributed Systems Architect."),
        HumanMessage(content=prompt),
    ])

    return {
        "active_branches": result.branches,
        "current_depth": depth + 1,
        "history": [f"Depth {depth + 1}: Generated {len(result.branches)} branches."],
    }


def evaluate_thoughts(state: ToTState) -> dict:
    """Scores each candidate branch against non-functional requirements."""
    scorer = llm.with_structured_output(BatchEvaluation)

    branches_text = "\n\n".join(
        f"ID: {b.id}\nPattern: {b.pattern_name}\nComponents: {b.components}\nTrade-offs: {b.trade_offs}"
        for b in state["active_branches"]
    )

    prompt = (
        f"Evaluate each candidate architecture rigorously against these requirements:\n"
        f"Problem: {state['problem_statement']}\n"
        f"Constraints: {state['constraints']}\n\n"
        f"Candidates:\n{branches_text}"
    )

    result: BatchEvaluation = scorer.invoke([
        SystemMessage(content="You are an Architecture Review Board evaluator. Be strict and objective.", default=""),
        HumanMessage(content=prompt),
    ])

    return {
        "evaluations": result.evaluations,
        "history": [
            f"Depth {state['current_depth']} Scores: "
            + ", ".join(f"{e.branch_id}={e.score}" for e in result.evaluations)
        ],
    }


def prune_branches(state: ToTState) -> dict:
    """Keeps top-K viable branches (Beam Search pruning) to prevent state explosion."""
    eval_map = {e.branch_id: e for e in state["evaluations"]}

    # Sort active branches by score descending and keep top 2
    ranked = sorted(
        state["active_branches"],
        key=lambda b: eval_map.get(b.id, ThoughtEvaluation(branch_id=b.id, score=0, rationale="", viable=False)).score,
        reverse=True,
    )
    beam_width = 2
    survivors = [
        b for b in ranked
        if eval_map.get(b.id) and eval_map[b.id].viable
    ][:beam_width]

    # Fallback: keep at least the single highest-scoring branch if all failed strict viability
    if not survivors and ranked:
        survivors = [ranked[0]]

    return {
        "active_branches": survivors,
        "history": [f"Pruned to {len(survivors)} branch(es): {[b.id for b in survivors]}"],
    }


def synthesize_solution(state: ToTState) -> dict:
    """Produces the final Architecture Decision Record (ADR) from the winning path."""
    winner = state["active_branches"][0]
    eval_summary = "\n".join(
        f"- {e.branch_id} (Score: {e.score}/10): {e.rationale}"
        for e in state["evaluations"]
    )

    prompt = (
        f"Produce a complete Architecture Decision Record (ADR) for the winning design.\n"
        f"Problem: {state['problem_statement']}\n"
        f"Constraints: {state['constraints']}\n\n"
        f"Winning Branch: {winner.pattern_name}\n"
        f"Components: {winner.components}\n"
        f"Known Trade-offs: {winner.trade_offs}\n\n"
        f"Review Board Notes:\n{eval_summary}\n\n"
        f"Include: 1) System Diagram (Mermaid), 2) Component Breakdown, "
        f"3) Why alternatives were rejected, and 4) Failure & Scaling Mitigations."
    )

    response = llm.invoke([
        SystemMessage(content="You are a Principal Architect writing a production ADR."),
        HumanMessage(content=prompt),
    ])

    return {"final_architecture": response.content}


# ---------------------------------------------------------
# 5. Conditional Routing & Graph Compilation
# ---------------------------------------------------------
def should_continue(state: ToTState) -> str:
    if state["current_depth"] < state["max_depth"] and len(state["active_branches"]) > 0:
        return "expand"
    return "synthesize"


builder = StateGraph(ToTState)
builder.add_node("expand", expand_thoughts)
builder.add_node("evaluate", evaluate_thoughts)
builder.add_node("prune", prune_branches)
builder.add_node("synthesize", synthesize_solution)

builder.add_edge(START, "expand")
builder.add_edge("expand", "evaluate")
builder.add_edge("evaluate", "prune")
builder.add_conditional_edges(
    "prune",
    should_continue,
    {
        "expand": "expand",
        "synthesize": "synthesize",
    },
)
builder.add_edge("synthesize", END)

tot_graph = builder.compile()


# ---------------------------------------------------------
# 6. Run Example
# ---------------------------------------------------------
if __name__ == "__main__":
    initial_state: ToTState = {
        "problem_statement": (
            "Design a multi-tenant real-time fraud detection pipeline processing"
            "5,000 payment events/sec with p99 inference latency under 40ms."
        ),
        "constraints": (
            "Must run on AWS, support strict tenant data isolation, handle bursty"
            "traffic 5x normal load, and keep monthly infrastructure cost predictable."
        ),
        "max_depth": 2,
        "current_depth": 0,
        "active_branches": [],
        "evaluations": [],
        "history": [],
        "final_architecture": None,
    }

    result = tot_graph.invoke(initial_state)

    print("=== REASONING TRACE ===")
    for step in result["history"]:
        print(" ->", step)

    print("\n=== FINAL ARCHITECTURE DECISION RECORD ===")
    print(result["final_architecture"])
