# https://github.com/aws-samples/langgraph-agents-with-amazon-bedrock/blob/main/Lab_1/Lab_1.ipynb

from typing import Annotated, TypedDict, Literal
import boto3
import operator

from langchain_aws import ChatBedrockConverse
from langgraph.graph import START, END, StateGraph
from pydantic import BaseModel, Field
from langchain_core.prompts import ChatPromptTemplate


bedrock_client = boto3.client("bedrock-runtime", region_name="us-east-1")
llm = ChatBedrockConverse(
    model="us.anthropic.claude-sonnet-5",
    client=bedrock_client
)


# ==========================================
# 2. Structured Schemas & Unified Graph State
# ==========================================
class DebateArgument(BaseModel):
    persona: str = Field(description="Role of the reviewer")
    recommended_option: str = Field(description="The specific technology option favored")
    pros: list[str] = Field(description="Key advantages from this persona's perspective")
    risks: list[str] = Field(description="Critical risks, bottlenecks, or hidden costs")


class CTODecision(BaseModel):
    chosen_strategy: str = Field(description="The winning technology choice and core architecture",default="")
    rationale: str = Field(description="Why this option beats the alternatives given the debate",default="")
    guardrails: list[str] = Field(description="Mandatory constraints the rollout plan must satisfy")


class ThoughtCandidates(BaseModel):
    thoughts: list[str] = Field(
        description="Distinct, actionable next phases in the technical rollout/migration plan."
    )


class ThoughtEvaluation(BaseModel):
    score: float = Field(
        description="Score from 0.0 to 10.0 evaluating zero-downtime safety, dependency order, and guardrails."
    )
    is_complete: bool = Field(
        description="True ONLY if this sequence represents a complete end-to-end rollout plan."
    )


class Branch(TypedDict):
    steps: list[str]
    score: float
    is_complete: bool


class HybridDecisionState(TypedDict):
    # Input
    problem: str

    # Stage 1: Multi-Agent Debate
    debate_arguments: Annotated[list[dict], operator.add]
    chosen_strategy: str
    guardrails: list[str]

    # Stage 2: Tree of Thoughts
    active_branches: list[Branch]
    depth: int
    max_depth: int
    branching_factor: int
    beam_width: int

    # Final Output
    final_adr: str


# ==========================================
# 3. Stage 1 Nodes: Multi-Agent Debate
# ==========================================
def _run_persona_review(state: HybridDecisionState, persona: str, focus: str) -> dict:
    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "You are a {persona} participating in a technical architecture review. "
            "Evaluate the problem strictly through the lens of: {focus}. "
            "Be candid about trade-offs and call out flaws in naive approaches.",
        ),
        ("user", "Technology Decision Problem:\n{problem}"),
    ])
    chain = prompt | llm.with_structured_output(DebateArgument, method="json_schema")
    res = chain.invoke({
        "persona": persona,
        "focus": focus,
        "problem": state["problem"],
    })
    return {"debate_arguments": [res.model_dump()]}


def architect_node(state: HybridDecisionState) -> dict:
    return _run_persona_review(
        state,
        persona="Principal Systems Architect",
        focus="scalability, latency, data consistency, coupling, and long-term maintainability",
    )


def finops_node(state: HybridDecisionState) -> dict:
    return _run_persona_review(
        state,
        persona="FinOps & DevOps Lead",
        focus="total cost of ownership (TCO), operational toil, team learning curve, and speed to market",
    )


def security_node(state: HybridDecisionState) -> dict:
    return _run_persona_review(
        state,
        persona="Cloud Security & Compliance Officer",
        focus="blast radius, IAM complexity, data encryption/residency, and auditability",
    )


def cto_judge_node(state: HybridDecisionState) -> dict:
    """Synthesizes the parallel debate into one binding technology decision + guardrails."""
    formatted_debate = ""
    for arg in state["debate_arguments"]:
        formatted_debate += (
            f"\n{arg['persona']} (Favors: {arg['recommended_option']})\n"
            f"- Pros: {', '.join(arg['pros'])}\n"
            f"- Risks: {', '.join(arg['risks'])}\n"
        )

    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "You are the CTO making a binding Architecture Decision. Weigh the competing arguments "
            "from Architecture, FinOps, and Security. Pick ONE clear winning strategy and define "
            "strict guardrails that the subsequent rollout plan must obey.",
        ),
        ("user", "Problem:\n{problem}\n\nDebate Transcript:\n{debate}"),
    ])
    chain = prompt | llm.with_structured_output(CTODecision)
    decision = chain.invoke({
        "problem": state["problem"],
        "debate": formatted_debate,
    })

    print(f"\n[Stage 1 Complete] CTO Selected Strategy: {decision.chosen_strategy}")
    return {
        "chosen_strategy": f"{decision.chosen_strategy} — {decision.rationale}",
        "guardrails": decision.guardrails,
    }


# ==========================================
# 4. Stage 2 Nodes: Tree of Thoughts Rollout
# ==========================================
def tot_generate_node(state: HybridDecisionState) -> dict:
    """Branches into k candidate rollout phases based on the CTO's chosen strategy."""
    k = state["branching_factor"]
    active_branches = state.get("active_branches") or [
        {"steps": [], "score": 0.0, "is_complete": False}
    ]

    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "You are a Technical Program Planner building a phased rollout plan. "
            "Given the chosen target architecture, mandatory guardrails, and steps planned so far, "
            "propose {k} distinct, logically ordered next phases. Avoid downtime and dependency deadlocks.",
        ),
        (
            "user",
            "Original Problem: {problem}\n"
            "Chosen Strategy: {strategy}\n"
            "Mandatory Guardrails: {guardrails}\n"
            "Rollout Phases Planned So Far:\n{history}",
        ),
    ])
    generator = prompt | llm.with_structured_output(ThoughtCandidates)
    new_branches: list[Branch] = []

    for branch in active_branches:
        if branch["is_complete"]:
            new_branches.append(branch)
            continue

        history = (
            "\n".join([f"Phase {i + 1}: {s}" for i, s in enumerate(branch["steps"])])
            or "None yet (Start with Phase 1)."
        )

        result = generator.invoke({
            "k": k,
            "problem": state["problem"],
            "strategy": state["chosen_strategy"],
            "guardrails": "; ".join(state["guardrails"]),
            "history": history,
        })

        for thought in result.thoughts[:k]:
            new_branches.append({
                "steps": branch["steps"] + [thought],
                "score": 0.0,
                "is_complete": False,
            })

    return {
        "active_branches": new_branches,
        "depth": state["depth"] + 1,
    }


def tot_evaluate_node(state: HybridDecisionState) -> dict:
    """Scores candidate rollout sequences against CTO guardrails and prunes to beam_width."""
    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "You are a Staff SRE & Migration Auditor. Score this partial or complete rollout plan "
            "from 0.0 to 10.0. Penalize plans that violate guardrails, introduce data-loss risk, "
            "or order dependencies backward. Set `is_complete` to True ONLY when cutover and "
            "decommissioning/verification are fully covered.",
        ),
        (
            "user",
            "Chosen Strategy: {strategy}\n"
            "Guardrails: {guardrails}\n"
            "Candidate Rollout Sequence:\n{path}",
        ),
    ])
    evaluator = prompt | llm.with_structured_output(ThoughtEvaluation)
    scored: list[Branch] = []

    for branch in state["active_branches"]:
        path_text = "\n".join([f"Phase {i + 1}: {s}" for i, s in enumerate(branch["steps"])])
        eval_res = evaluator.invoke({
            "strategy": state["chosen_strategy"],
            "guardrails": "; ".join(state["guardrails"]),
            "path": path_text,
        })
        scored.append({
            "steps": branch["steps"],
            "score": eval_res.score,
            "is_complete": eval_res.is_complete,
        })

    scored.sort(key=lambda b: b["score"], reverse=True)
    pruned = scored[: state["beam_width"]]

    top_score = pruned[0]["score"] if pruned else 0.0
    print(
        f"[Stage 2 - ToT Depth {state['depth']}] "
        f"Kept {len(pruned)}/{len(scored)} branches | Top Score: {top_score}"
    )
    return {"active_branches": pruned}


def should_continue_tot(state: HybridDecisionState) -> str:
    if not state["active_branches"]:
        return "synthesize_adr"

    top = state["active_branches"][0]
    if top["is_complete"] and top["score"] >= 8.5:
        return "synthesize_adr"
    if state["depth"] >= state["max_depth"]:
        return "synthesize_adr"
    return "expand"


def synthesize_adr_node(state: HybridDecisionState) -> dict:
    """Compiles the Debate decision + Winning ToT rollout plan into a formal ADR."""
    winning_steps = (
        "\n".join([f"{i + 1}. {s}" for i, s in enumerate(state["active_branches"][0]["steps"])])
    )
    debate_summary = "\n".join([f"- {a['persona']}: Favored {a['recommended_option']} "
        f"(Key risk flagged: {a['risks'][0] if a['risks'] else 'None'})"
        for a in state["debate_arguments"]
    ])

    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "Write a crisp, executive-ready Architecture Decision Record (ADR) in Markdown with "
            "sections: Context, Options & Debate Summary, Final Decision, Guardrails, and Phased Rollout Plan.",
        ),
        (
            "user",
            "Problem:\n{problem}\n\n"
            "Debate Summary:\n{debate}\n\n"
            "CTO Decision:\n{strategy}\n\n"
            "Guardrails:\n{guardrails}\n\n"
            "Winning ToT Rollout Sequence:\n{steps}",
        ),
    ])

    response = (prompt | llm).invoke({
        "problem": state["problem"],
        "debate": debate_summary,
        "strategy": state["chosen_strategy"],
        "guardrails": "\n".join([f"- {g}" for g in state["guardrails"]]),
        "steps": winning_steps,
    })

    return {"final_adr": response.content}


# ==========================================
# 5. Wire the Hybrid LangGraph
# ==========================================
builder = StateGraph(HybridDecisionState)

# Stage 1 Nodes
builder.add_node("architect", architect_node)
builder.add_node("finops", finops_node)
builder.add_node("security", security_node)
builder.add_node("cto_judge", cto_judge_node)

# Stage 2 Nodes
builder.add_node("tot_generate", tot_generate_node)
builder.add_node("tot_evaluate", tot_evaluate_node)
builder.add_node("synthesize_adr", synthesize_adr_node)

# Fan-out START -> 3 Parallel Debate Reviewers -> Fan-in CTO Judge
builder.add_edge(START, "architect")
builder.add_edge(START, "finops")
builder.add_edge(START, "security")
builder.add_edge("architect", "cto_judge")
builder.add_edge("finops", "cto_judge")
builder.add_edge("security", "cto_judge")

# Transition from Debate Decision -> Tree of Thoughts Rollout
builder.add_edge("cto_judge", "tot_generate")
builder.add_edge("tot_generate", "tot_evaluate")
builder.add_conditional_edges(
    "tot_evaluate",
    should_continue_tot,
    {
        "expand": "tot_generate",
        "synthesize_adr": "synthesize_adr",
    },
)
builder.add_edge("synthesize_adr", END)

hybrid_graph = builder.compile()


# ==========================================
# 6. Execute Example
# ==========================================
if __name__ == "__main__":
    initial_state: HybridDecisionState = {
        "problem": (
            "We have a single-region RDS PostgreSQL handling 15,000 writes/sec "
            "with strict FedRAMP compliance and a 99.99% uptime SLA. We need to scale with 4-person platform team."
        ),
        "debate_arguments": [],
        "chosen_strategy": "",
        "guardrails": [],
        "active_branches": [],
        "depth": 0,
        "max_depth": 4,
        "branching_factor": 2,
        "beam_width": 2,
        "final_adr": "",
    }

    result = hybrid_graph.invoke(initial_state)
    print("\n================ FINAL ADR ================\n")
    print(result["final_adr"])
