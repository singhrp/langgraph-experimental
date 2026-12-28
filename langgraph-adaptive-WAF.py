
from __future__ import annotations

import operator
from typing import Annotated, Literal, TypedDict

from langchain_aws import ChatAnthropicBedrock
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, Send, interrupt
from pydantic import BaseModel, Field
import boto3

bedrock_client = boto3.client("bedrock-runtime", region_name="us-east-1")


# Initialize Bedrock Converse model with bound tools
llm = ChatAnthropicBedrock(
    model="us.anthropic.claude-sonnet-5",
    client=bedrock_client,
    max_tokens=16000,
    thinking={"type": "adaptive", "display": "summarized"},
    output_config={"effort": "high"},
)


Pillar = Literal[
    "operational_excellence",
    "security",
    "reliability",
    "performance_efficiency",
    "cost_optimization",
    "sustainability",
]

ALL_PILLARS: list[Pillar] = [
    "operational_excellence",
    "security",
    "reliability",
    "performance_efficiency",
    "cost_optimization",
    "sustainability",
]

DEFAULT_WEIGHTS: dict[Pillar, float] = {
    "operational_excellence": 0.15,
    "security": 0.25,
    "reliability": 0.20,
    "performance_efficiency": 0.15,
    "cost_optimization": 0.15,
    "sustainability": 0.10,
}


class PillarAssessment(BaseModel):
    pillar: Pillar
    scope: Literal["cloud_foundations", "cloud_workload"] = "cloud_workload"
    scores_by_option: dict[str, int] = Field(description="1-5 per option (5 = strongest)")
    high_risk_issues: list[str] = Field(default_factory=list)
    medium_risk_issues: list[str] = Field(default_factory=list)
    mitigations: list[str] = Field(default_factory=list)
    evidence_gaps: list[str] = Field(default_factory=list)


class ScoredSummary(BaseModel):
    weighted_totals: dict[str, float]
    ranked_options: list[str]
    blocking_pillars: list[Pillar]
    has_blocking_risk: bool


class AdrDraft(BaseModel):
    recommended_option: str
    tradeoff_analysis: str
    risk_acceptances: list[str]
    adr_markdown: str


class WellArchState(TypedDict):
    problem_statement: str
    foundations_baseline: list[str]  # Account/org controls already inherited
    constraints: list[str]
    options: list[str]
    weights: dict[Pillar, float]
    assessments: Annotated[list[PillarAssessment], operator.add]
    scored: ScoredSummary | None
    draft: AdrDraft | None
    revision_count: int
    max_revisions: int
    arb_decision: dict | None


class PillarInput(TypedDict):
    pillar: Pillar
    problem_statement: str
    foundations_baseline: list[str]
    constraints: list[str]
    options: list[str]
    revision_count: int

'''
def build_llm(model_id: str, region_name: str = "us-west-2") -> ChatAnthropicBedrock:
    return ChatAnthropicBedrock(
        model=model_id,
        region_name=region_name,
        temperature=0.1,
        max_tokens=4096,
    )
'''

def fan_out_pillars(state: WellArchState) -> list[Send]:
    return [
        Send(
            "evaluate_pillar",
            {
                "pillar": pillar,
                "problem_statement": state["problem_statement"],
                "foundations_baseline": state["foundations_baseline"],
                "constraints": state["constraints"],
                "options": state["options"],
                "revision_count": state["revision_count"],
            },
        )
        for pillar in ALL_PILLARS
    ]


def make_pillar_node(llm: ChatAnthropicBedrock):
    structured = llm.with_structured_output(PillarAssessment)

    def evaluate_pillar(payload: PillarInput) -> dict:
        prompt = (
            f"Evaluate using the AWS Well-Architected '{payload['pillar']}' pillar "
            f"(revision {payload['revision_count']}).\n"
            f"Inherited Cloud Foundations (do not re-litigate unless overridden): {payload['foundations_baseline']}\n"
            f"Problem: {payload['problem_statement']}\n"
            f"Constraints: {payload['constraints']}\n"
            f"Options: {payload['options']}\n"
            "Score each option 1-5, flag high_risk_issues and medium_risk_issues, "
            "provide mitigations, and list missing evidence_gaps."
        )
        result = structured.invoke(prompt)
        result.pillar = payload["pillar"]
        return {"assessments": [result]}

    return evaluate_pillar


def score_deterministically_node(state: WellArchState) -> dict:
    # Keep the latest assessment per pillar across revision loops.
    latest: dict[Pillar, PillarAssessment] = {a.pillar: a for a in state["assessments"]}
    weights = state["weights"]

    totals: dict[str, float] = {}
    for opt in state["options"]:
        total = 0.0
        for pillar, w in weights.items():
            assessment = latest.get(pillar)
            score = assessment.scores_by_option.get(opt, 0) if assessment else 0
            total += score * w
        totals[opt] = round(total, 3)

    ranked = sorted(state["options"], key=lambda o: totals.get(o, 0.0), reverse=True)
    blocking_pillars = [
        p
        for p, a in latest.items()
        if a.high_risk_issues or (p == "security" and a.evidence_gaps)
    ]

    return {
        "scored": ScoredSummary(
            weighted_totals=totals,
            ranked_options=ranked,
            blocking_pillars=blocking_pillars,
            has_blocking_risk=bool(blocking_pillars),
        ),
        "revision_count": state["revision_count"] + 1,
    }


def make_draft_adr_node(llm: ChatAnthropicBedrock):
    structured = llm.with_structured_output(AdrDraft)

    def draft_adr(state: WellArchState) -> dict:
        latest = {a.pillar: a for a in state["assessments"]}
        scored = state["scored"]
        prompt = (
            "Draft a Well-Architected ADR from these deterministic scores and pillar findings.\n"
            f"Ranked options: {scored.ranked_options if scored else []}\n"
            f"Weighted totals: {scored.weighted_totals if scored else {}}\n"
            f"Blocking pillars: {scored.blocking_pillars if scored else []}\n"
            f"Pillar assessments: {[a.model_dump() for a in latest.values()]}\n"
            "Explain cross-pillar trade-offs (e.g., Security vs. Cost/Latency) and list risk acceptances."
        )
        return {"draft": structured.invoke(prompt)}

    return draft_adr


def route_after_scoring(state: WellArchState) -> Literal["fan_out", "draft_adr"]:
    scored = state["scored"]
    if (
        scored
        and scored.has_blocking_risk
        and state["revision_count"] < state["max_revisions"]
    ):
        return "fan_out"
    return "draft_adr"


def arb_gate_node(state: WellArchState) -> dict:
    scored = state["scored"]
    draft = state["draft"]
    decision = interrupt(
        {
            "ranked_options": scored.ranked_options if scored else [],
            "weighted_totals": scored.weighted_totals if scored else {},
            "blocking_pillars": scored.blocking_pillars if scored else [],
            "recommended_option": draft.recommended_option if draft else None,
            "risk_acceptances": draft.risk_acceptances if draft else [],
        }
    )
    return {"arb_decision": decision}


def finalize_node(state: WellArchState) -> dict:
    draft = state["draft"]
    arb = state.get("arb_decision") or {}
    if not draft:
        return {}
    appendix = (
        f"\n\n## Well-Architected ARB Sign-Off\n"
        f"- Status: {arb.get('status', 'pending')}\n"
        f"- Reviewer: {arb.get('reviewer', 'unassigned')}\n"
    )
    return {"draft": draft.model_copy(update={"adr_markdown": draft.adr_markdown + appendix})}


def build_well_arch_graph():

    builder = StateGraph(WellArchState)
    builder.add_node("evaluate_pillar", make_pillar_node(llm))
    builder.add_node("score_deterministically", score_deterministically_node)
    builder.add_node("draft_adr", make_draft_adr_node(llm))
    builder.add_node("arb_gate", arb_gate_node)
    builder.add_node("finalize", finalize_node)

    builder.add_conditional_edges(START, fan_out_pillars, ["evaluate_pillar"])
    builder.add_edge("evaluate_pillar", "score_deterministically")
    builder.add_conditional_edges(
        "score_deterministically",
        route_after_scoring,
        {"fan_out": "evaluate_pillar", "draft_adr": "draft_adr"},
    )
    builder.add_edge("draft_adr", "arb_gate")
    builder.add_edge("arb_gate", "finalize")
    builder.add_edge("finalize", END)

    return builder.compile(checkpointer=MemorySaver())


if __name__ == "__main__":
    graph = build_well_arch_graph()
    config = {"configurable": {"thread_id": "wa-adr-101"}, "recursion_limit": 30}

    state: WellArchState = {
        "problem_statement": "Choose inference routing for enterprise LangGraph agents.",
        "foundations_baseline": ["AWS Organizations SCPs", "VPC PrivateLink", "KMS CMK"],
        "constraints": ["HIPAA/SOC2", "p95 TTFT < 1.2s", "Budget cap $25k/mo"],
        "options": [
            "ChatAnthropicBedrock (single-region)",
            "ChatAnthropicBedrock (cross-region inference profile)",
            "Hybrid Haiku router + Sonnet worker on Bedrock",
        ],
        "weights": DEFAULT_WEIGHTS,
        "assessments": [],
        "scored": None,
        "draft": None,
        "revision_count": 0,
        "max_revisions": 2,
        "arb_decision": None,
    }

    paused = graph.invoke(state, config=config)
    print("ARB interrupt payload:", paused.get("__interrupt__"))

    final = graph.invoke(
        Command(resume={"status": "approved_with_waiver", "reviewer": "distinguished-arch"}),
        config=config,
    )
    print(final["draft"].adr_markdown)