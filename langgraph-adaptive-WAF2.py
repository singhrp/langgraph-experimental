from __future__ import annotations

from dataclasses import dataclass
import operator
import re
from typing import Annotated, Any, Literal, TypedDict

import boto3
from langchain_aws import ChatAnthropicBedrock
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field
import boto3

#bedrock_client = boto3.client("bedrock-runtime", region_name="us-east-1")


PillarName = Literal[
    "Operational Excellence",
    "Security",
    "Reliability",
    "Performance Efficiency",
    "Cost Optimization",
    "Sustainability",
]

PRICING_PER_1M: dict[str, dict[str, float]] = {
    "us.anthropic.claude-sonnet-5": {"input": 3.00, "output": 15.00},
}


@dataclass(frozen=True)
class PrincipleSpec:
    name: str
    source: Literal["AWS_WA", "CYBER_DEFENSE", "AGENTIC_AI"]
    required_evidence: str
    failure_mode: str


PILLAR_SPECS: dict[PillarName, list[PrincipleSpec]] = {
    "Operational Excellence": [
        PrincipleSpec("Perform operations as code", "AWS_WA", "Versioned IaC & policy-as-code", "Manual drift & unreviewed changes"),
        PrincipleSpec("Make frequent, small, reversible changes", "AWS_WA", "Canary/blue-green & fast rollback", "Large-blast-radius releases"),
        PrincipleSpec("Refine operations procedures frequently", "AWS_WA", "Game-day updates & runbook SLAs", "Stale incident playbooks"),
        PrincipleSpec("Anticipate failure", "AWS_WA", "Chaos tests & synthetic probes", "Silent dependency degradation"),
        PrincipleSpec("Learn from all operational failures", "AWS_WA", "Blameless RCA & tracked fixes", "Recurring outages"),
    ],
    "Security": [
        PrincipleSpec("Implement a strong identity foundation", "AWS_WA", "SSO, MFA, OIDC/IAM least privilege", "Standing or shared credentials"),
        PrincipleSpec("Enable traceability", "AWS_WA", "CloudTrail, flow logs, SIEM alerts", "Blind forensics & delayed IR"),
        PrincipleSpec("Apply security at all layers", "AWS_WA", "Edge WAF, SG/NACLs, IAM, app auth", "Single-control bypass"),
        PrincipleSpec("Automate security best practices", "AWS_WA", "CI security gates & drift guards", "Human misconfiguration"),
        PrincipleSpec("Protect data in transit and at rest", "AWS_WA", "TLS 1.2+, KMS CMK, scoped grants", "Cleartext or cross-tenant leaks"),
        PrincipleSpec("Keep people away from data", "AWS_WA", "JIT/no-standing DB & vault access", "Operator exfiltration or error"),
        PrincipleSpec("Prepare for security events", "AWS_WA", "Tested IR runbooks & clean rooms", "Extended containment & ransom"),
    ],
    "Reliability": [
        PrincipleSpec("Automatically recover from failure", "AWS_WA", "Health checks, failover, circuit breakers", "Manual multi-hour recovery"),
        PrincipleSpec("Test recovery procedures", "AWS_WA", "Scheduled RTO/RPO & DR drills", "Untested backup restores"),
        PrincipleSpec("Scale horizontally to aggregate workload", "AWS_WA", "Stateless workers & queue sharding", "Single-node saturation"),
        PrincipleSpec("Stop guessing capacity", "AWS_WA", "Quota headroom alerts & load tests", "Throttling during spikes"),
        PrincipleSpec("Manage change through automation", "AWS_WA", "Automated config validation", "Broken prod hotfixes"),
    ],
    "Performance Efficiency": [
        PrincipleSpec("Democratize advanced technologies", "AWS_WA", "Managed vector/AI/auth primitives", "Brittle custom infrastructure"),
        PrincipleSpec("Go global in minutes", "AWS_WA", "Multi-region endpoints & replication", "High cross-continental latency"),
        PrincipleSpec("Use serverless architectures", "AWS_WA", "Event-driven/ephemeral compute", "Idle provisioned capacity"),
        PrincipleSpec("Experiment more often", "AWS_WA", "Isolated eval harnesses & flags", "Blind model/index swaps"),
        PrincipleSpec("Consider mechanical sympathy", "AWS_WA", "Index tuning, batching, connection pools", "CPU/IO/token bottlenecks"),
    ],
    "Cost Optimization": [
        PrincipleSpec("Implement FinOps", "AWS_WA", "Budgets, anomalies, unit-cost owners", "Unmonitored spend spikes"),
        PrincipleSpec("Adopt a consumption model", "AWS_WA", "Pay-per-use & scale-to-zero", "Fixed over-provisioning"),
        PrincipleSpec("Measure overall efficiency", "AWS_WA", "Cost per task/query & cache rates", "High spend per outcome"),
        PrincipleSpec("Stop spending money on undifferentiated heavy lifting", "AWS_WA", "Managed KMS, IdP, Bedrock APIs", "Maintained security/infra toil"),
        PrincipleSpec("Analyze and attribute expenditure", "AWS_WA", "Mandatory cost-allocation tags", "Unattributable cloud/LLM bills"),
    ],
    "Sustainability": [
        PrincipleSpec("Understand your impact", "AWS_WA", "Carbon/compute telemetry per workload", "Unmeasured footprint"),
        PrincipleSpec("Establish sustainability goals", "AWS_WA", "Efficiency targets per release", "Unbounded growth"),
        PrincipleSpec("Maximize utilization", "AWS_WA", "Bin-packing, batching, tiering", "Stranded compute/storage"),
        PrincipleSpec("Anticipate and adopt new hardware/software", "AWS_WA", "Graviton, distilled/quantized models", "Legacy inefficiency"),
        PrincipleSpec("Reduce downstream impact", "AWS_WA", "Lifecycle policies & lean payloads", "Excessive transfer/retention"),
    ],
}

CYBER_DEFENSE_OVERLAY: list[PrincipleSpec] = [
    PrincipleSpec("Explicit verification", "CYBER_DEFENSE", "Per-request auth, posture, mTLS", "Implicit VPN/VLAN trust"),
    PrincipleSpec("Blast-radius containment", "CYBER_DEFENSE", "Tier-0 isolation & egress allowlists", "Lateral pivot to core planes"),
    PrincipleSpec("Telemetry-first engineering", "CYBER_DEFENSE", "Schema SLAs & correlation IDs", "Un-monitorable deployments"),
    PrincipleSpec("Assume-breach validation", "CYBER_DEFENSE", "BAS/purple-team & drift checks", "Silent control decay"),
]

AGENTIC_AI_OVERLAY: list[PrincipleSpec] = [
    PrincipleSpec("Least-privilege tool & MCP scoping", "AGENTIC_AI", "Allowlisted tools & human approvals", "Unintended write/exfil actions"),
    PrincipleSpec("Untrusted-input & memory isolation", "AGENTIC_AI", "Prompt-injection guards & tenant RAG ACLs", "Cross-tenant data poisoning"),
    PrincipleSpec("Loop, fan-out, and budget circuit breakers", "AGENTIC_AI", "Recursion caps & USD budget gates", "Runaway token bills"),
]


def merge_cost_maps(left: dict[str, float], right: dict[str, float]) -> dict[str, float]:
    merged = dict(left)
    for key, value in right.items():
        merged[key] = merged.get(key, 0.0) + value
    return merged


def redact_secrets(text: str) -> str:
    return re.sub(
        r"(?i)(bearer\s+|api[_-]?key=|aws_secret_access_key=|sk-)[A-Za-z0-9._/-]+",
        r"\1[REDACTED]",
        text,
    )


class PrincipleAssessment(BaseModel):
    principle: str = Field(
        ...,
        description="Design principle from the pillar baseline or active overlay",
    )
    source: Literal["AWS_WA", "CYBER_DEFENSE", "AGENTIC_AI"] = "AWS_WA"
    status: Literal["ALIGNED", "GAP", "ASSUMPTION"]
    severity: Literal["HIGH", "MEDIUM", "LOW"]
    evidence_cited: str = Field(..., description="Concrete control or missing evidence")
    recommendation: str
    aws_primitive: str
    validation_gate: str = Field(
        default="",
        description="Required check or owner when status is ASSUMPTION or GAP",
    )


class PillarReport(BaseModel):
    pillar: PillarName
    assessments: list[PrincipleAssessment]


class FrameworkState(TypedDict):
    workload_name: str
    workload_spec: str
    context_inputs: dict[str, str]
    uses_agents: bool
    enable_cyber_overlay: bool
    pillar_reports: Annotated[list[PillarReport], operator.add]
    revision_count: int
    framework_markdown: str
    max_budget_usd: float
    estimated_cost_usd: Annotated[float, operator.add]
    total_tokens: Annotated[int, operator.add]
    cost_by_node: Annotated[dict[str, float], merge_cost_maps]
    budget_exceeded: bool
    stopped_reason: str


def build_bedrock_llm(
    model: str = "us.anthropic.claude-sonnet-5",
    region_name: str = "us-east-1",
) -> ChatAnthropicBedrock:
    client = boto3.client("bedrock-runtime", region_name=region_name)
    return ChatAnthropicBedrock(
        model=model,
        region_name=region_name,
        client=client,
        max_tokens=10000,
    )


def get_applicable_specs(
    pillar_name: PillarName,
    uses_agents: bool,
    enable_cyber_overlay: bool,
) -> list[PrincipleSpec]:
    specs = list(PILLAR_SPECS[pillar_name])
    if enable_cyber_overlay and pillar_name in ("Security", "Reliability", "Cost Optimization"):
        specs.extend(CYBER_DEFENSE_OVERLAY)
    if uses_agents and pillar_name in ("Security", "Reliability", "Cost Optimization"):
        specs.extend(AGENTIC_AI_OVERLAY)
    return specs


def _extract_usage_tokens(raw_msg: Any, prompt: str, completion_json: str) -> tuple[int, int]:
    usage = getattr(raw_msg, "usage_metadata", None) or {}
    input_tokens = int(usage.get("input_tokens") or max(1, len(prompt) // 4))
    output_tokens = int(usage.get("output_tokens") or max(1, len(completion_json) // 4))
    return input_tokens, output_tokens


def make_pillar_node(pillar_name: PillarName, llm: ChatAnthropicBedrock, model_name: str):
    structured_llm = llm.with_structured_output(PillarReport, include_raw=True)
    node_name = f"eval_{pillar_name.lower().replace(' ', '_')}"

    def evaluate_pillar(state: FrameworkState) -> dict[str, Any]:
        specs = get_applicable_specs(
            pillar_name=pillar_name,
            uses_agents=state["uses_agents"],
            enable_cyber_overlay=state["enable_cyber_overlay"],
        )
        safe_spec = redact_secrets(state["workload_spec"])
        spec_lines = [
            f"- [{s.source}] {s.name} | evidence: {s.required_evidence} | failure_mode: {s.failure_mode}"
            for s in specs
        ]

        prior_security_block = ""
        if pillar_name == "Security" and state["revision_count"] > 0:
            prior_reports = [r for r in state["pillar_reports"] if r.pillar == "Security"]
            if prior_reports:
                prior_security_block = (
                    "\nPrior Security Report (resolve or explicitly justify remaining gaps):\n"
                    f"{prior_reports[-1].model_dump_json()}\n"
                )

        prompt = (
            f"Evaluate the workload against EVERY principle below for pillar '{pillar_name}'.\n"
            f"Require concrete evidence for ALIGNED; mark ASSUMPTION if unverified.\n"
            f"Principles:\n" + "\n".join(spec_lines) + "\n"
            f"Workload: {state['workload_name']}\n"
            f"Context Inputs: {state.get('context_inputs', {})}\n"
            f"<workload_spec>\n{safe_spec}\n</workload_spec>\n"
            f"Uses AI Agents: {state['uses_agents']}\n"
            f"{prior_security_block}"
        )

        result = structured_llm.invoke(prompt)
        parsed: PillarReport = result["parsed"].model_copy(update={"pillar": pillar_name})
        raw_msg = result.get("raw")

        in_tok, out_tok = _extract_usage_tokens(raw_msg, prompt, parsed.model_dump_json())
        rates = PRICING_PER_1M.get(model_name, {"input": 3.00, "output": 15.00})
        delta_usd = (in_tok * rates["input"] + out_tok * rates["output"]) / 1_000_000

        return {
            "pillar_reports": [parsed],
            "total_tokens": in_tok + out_tok,
            "estimated_cost_usd": delta_usd,
            "cost_by_node": {node_name: delta_usd},
        }

    evaluate_pillar.__name__ = node_name
    return evaluate_pillar


def synthesize_framework(state: FrameworkState) -> dict[str, Any]:
    latest_by_pillar: dict[PillarName, PillarReport] = {}
    for report in state["pillar_reports"]:
        latest_by_pillar[report.pillar] = report

    budget_exceeded = state["estimated_cost_usd"] >= state["max_budget_usd"]
    stopped_reason = "budget_exhausted" if budget_exceeded else ""

    lines = [
        f"# Well-Architected & Defense Review: {state['workload_name']}",
        f"- **Agentic AI Overlay:** `{state['uses_agents']}`",
        f"- **Cyber Defense Overlay:** `{state['enable_cyber_overlay']}`",
        f"- **Estimated Cost (USD):** `${state['estimated_cost_usd']:.4f}` / `${state['max_budget_usd']:.2f}`",
        f"- **Budget Exceeded:** `{budget_exceeded}`",
        "",
    ]

    for pillar_name in PILLAR_SPECS:
        report = latest_by_pillar.get(pillar_name)
        if not report:
            continue
        lines.append(f"## {pillar_name}")
        for item in report.assessments:
            gate = f" | Gate: {item.validation_gate}" if item.validation_gate else ""
            lines.append(
                f"- **[{item.severity} | {item.status} | {item.source}] {item.principle}:** "
                f"{item.recommendation} *(Target: {item.aws_primitive}{gate})*"
            )
        lines.append("")

    return {
        "framework_markdown": "\n".join(lines).strip(),
        "revision_count": state["revision_count"] + 1,
        "budget_exceeded": budget_exceeded,
        "stopped_reason": stopped_reason,
    }


def route_after_synthesis(state: FrameworkState) -> Literal["refine_security", "done"]:
    if state["estimated_cost_usd"] >= state["max_budget_usd"]:
        return "done"

    latest_by_pillar: dict[PillarName, PillarReport] = {}
    for report in state["pillar_reports"]:
        latest_by_pillar[report.pillar] = report

    latest_security = latest_by_pillar.get("Security")
    has_high_gap = bool(
        latest_security
        and any(a.severity == "HIGH" and a.status == "GAP" for a in latest_security.assessments)
    )
    if has_high_gap and state["revision_count"] < 2:
        return "refine_security"
    return "done"


def build_graph(
    region_name: str = "us-east-1",
    model: str = "us.anthropic.claude-sonnet-4-6",
):
    llm = build_bedrock_llm(model=model, region_name=region_name)
    builder = StateGraph(FrameworkState)

    for pillar_name in PILLAR_SPECS:
        node_name = pillar_name.lower().replace(" ", "_")
        builder.add_node(node_name, make_pillar_node(pillar_name, llm, model))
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
            "context_inputs": {
                "onboarding": "Managed tenant onboarding via IaC",
                "faq": "See internal platform runbooks",
            },
            "uses_agents": True,
            "enable_cyber_overlay": True,
            "pillar_reports": [],
            "revision_count": 0,
            "framework_markdown": "",
            "max_budget_usd": 1.00,
            "estimated_cost_usd": 0.0,
            "total_tokens": 0,
            "cost_by_node": {},
            "budget_exceeded": False,
            "stopped_reason": "",
        },
        config={"recursion_limit": 25},
    )
    print(output["framework_markdown"])