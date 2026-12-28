
from __future__ import annotations
import operator
from typing import Annotated, Literal, TypedDict
from langchain_aws import ChatAnthropicBedrock
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field
import boto3

bedrock_client = boto3.client("bedrock-runtime", region_name="us-east-1")


class PrincipleAssessment(BaseModel):
    principle: str = Field(..., description="Design principle from the pillar baseline or active security overlay")
    status: Literal["ALIGNED", "GAP", "ASSUMPTION"]
    severity: Literal["HIGH", "MEDIUM", "LOW"]
    recommendation: str
    aws_primitive: str
    source: Literal["AWS_WA", "CYBER_DEFENSE_OVERLAY"] = "AWS_WA"


class PillarReport(BaseModel):
    pillar: Literal[
        "Operational Excellence",
        "Security",
        "Reliability",
        "Performance Efficiency",
        "Cost Optimization",
        "Sustainability",
    ]
    assessments: list[PrincipleAssessment]


class FrameworkState(TypedDict):
    workload_name: str
    workload_spec: str
    uses_agents: bool
    pillar_reports: Annotated[list[PillarReport], operator.add]
    revision_count: int
    framework_markdown: str


PILLAR_PRINCIPLES: dict[str, list[str]] = {
    "Operational Excellence": [
        "Perform operations as code",
        "Customer on-boarding",
        "Patterns and FAQ",
        "Make frequent, small, reversible changes",
        "Refine operations procedures frequently",
        "Anticipate failure",
        "Learn from all operational failures",
    ],
    "Security": [
        "Enable traceability",
        "Network protection",
        "Apply security at all layers",
        "Automate security best practices",
        "Protect data in transit and at rest",
        "Minimize Lateral movement",
        "Risks with Moving Target Defense",
        "Keep people away from data",
        "Explicit verification: Authenticate and authorize every user, device, workload, and API call per session and context—never by network location alone.",
        "Blast-radius containment: Segment identities, networks, and cloud accounts so a single compromise cannot pivot laterally to tier-0 assets.",
        "Telemetry-first engineering: Require structured logs, identity signals, and network flows before deploying new services.",
        "Assume-breach validation: Pair preventative controls with adversary emulation, tabletop exercises, and automated recovery drills."
    ],
    "Reliability": [
        "Automatically recover from failure",
        "Test recovery procedures",
        "Scale horizontally to aggregate workload",
        "Stop guessing capacity",
        "Manage change through automation",
    ],
    "Performance Efficiency": [
        "Democratize advanced technologies",
        "Go global in minutes",
        "Use serverless architectures",
        "Experiment more often",
        "Consider mechanical sympathy",
    ],
    "Cost Optimization": [
        "Implement FinOps",
        "Adopt a consumption model",
        "Measure overall efficiency",
        "Stop spending money on undifferentiated heavy lifting",
        "Analyze and attribute expenditure",
    ],
    "Sustainability": [
        "Understand your impact",
        "Establish sustainability goals",
        "Maximize utilization",
        "Anticipate and adopt new hardware/software",
        "Reduce downstream impact",
    ],
}


def build_sonnet_bedrock_llm(
    model: str = "us.anthropic.claude-sonnet-5",
    region_name: str = "us-east-1",
) -> ChatAnthropicBedrock:
    # Check your AWS account's enabled Bedrock model IDs / inference profiles
    # for the target Region before running.
    return ChatAnthropicBedrock(
        model=model,
        region_name=region_name,
        client=bedrock_client,
        max_tokens=4096,
    )


def make_pillar_node(pillar_name: str, llm: ChatAnthropicBedrock):
    structured_llm = llm.with_structured_output(PillarReport)
    principles = PILLAR_PRINCIPLES[pillar_name]

    def evaluate_pillar(state: FrameworkState) -> dict:
        prompt = (
            f"Evaluate the workload against EVERY design principle in the AWS Well-Architected "
            f"pillar '{pillar_name}'.\n"
            f"Principles: {principles}\n"
            f"Workload: {state['workload_name']}\n"
            f"Architecture Spec: {state['workload_spec']}\n"
            f"Uses AI Agents (apply Agentic AI Lens controls where relevant): {state['uses_agents']}"
        )
        report: PillarReport = structured_llm.invoke(prompt)
        report.pillar = pillar_name  # type: ignore[assignment]
        return {"pillar_reports": [report]}

    evaluate_pillar.__name__ = f"eval_{pillar_name.lower().replace(' ', '_')}"
    return evaluate_pillar


def synthesize_framework(state: FrameworkState) -> dict:
    latest_by_pillar: dict[str, PillarReport] = {}
    for report in state["pillar_reports"]:
        latest_by_pillar[report.pillar] = report

    lines = [
        f"# AWS Well-Architected Framework: {state['workload_name']}",
        f"**Agentic AI Lens Enabled:** `{state['uses_agents']}`",
        "",
    ]
    for pillar_name in PILLAR_PRINCIPLES:
        report = latest_by_pillar.get(pillar_name)
        if not report:
            continue
        lines.append(f"## {pillar_name}")
        for item in report.assessments:
            lines.append(
                f"- **[{item.severity} | {item.status}] {item.principle}:** "
                f"{item.recommendation} *(Target: {item.aws_primitive})*"
            )
        lines.append("")

    return {
        "framework_markdown": "\n".join(lines).strip(),
        "revision_count": state["revision_count"] + 1,
    }


def route_after_synthesis(state: FrameworkState) -> Literal["refine_security", "done"]:
    has_high_gap = any(
        a.severity == "HIGH" and a.status == "GAP"
        for r in state["pillar_reports"]
        for a in r.assessments
    )
    if has_high_gap and state["revision_count"] < 2:
        return "refine_security"
    return "done"


def build_graph(region_name: str = "us-east-1", model: str = "us.anthropic.claude-sonnet-5"):
    llm = build_sonnet_bedrock_llm(model=model, region_name=region_name)
    builder = StateGraph(FrameworkState)

    for pillar_name in PILLAR_PRINCIPLES:
        node_name = pillar_name.lower().replace(" ", "_")
        builder.add_node(node_name, make_pillar_node(pillar_name, llm))
        builder.add_edge(START, node_name)
        builder.add_edge(node_name, "synthesize")

    builder.add_node("synthesize", synthesize_framework)
    builder.add_conditional_edges(
        "synthesize",
        route_after_synthesis,
        {"refine_security": "security", "done": END},
    )
    return builder.compile()


if __name__ == "__main__":
    graph = build_graph(region_name="us-east-1", model="us.anthropic.claude-sonnet-4-6")
    output = graph.invoke(
        {
            "workload_name": "Cross boundary network access",
            "workload_spec": "AWS Cloud services accessing data to on-premises database servers",
            "uses_agents": True,
            "pillar_reports": [],
            "revision_count": 0,
            "framework_markdown": "",
        }
    )
    print(output["framework_markdown"])

#             "workload_name": "Multi-Tenant RAG Support Agent",
#            "workload_spec": "Amazon Bedrock + pgvector + ECS Fargate + API Gateway",    