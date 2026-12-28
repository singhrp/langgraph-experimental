# https://github.com/aws-samples/langgraph-agents-with-amazon-bedrock/blob/main/Lab_1/Lab_1.ipynb

import operator
from typing import Annotated, List, Literal, TypedDict
import boto3
from botocore.config import Config
from pydantic import BaseModel, Field
from langchain_aws import ChatBedrockConverse
from langgraph.graph import StateGraph, START, END

# 1. Configure Bedrock Client with generous timeout for structured generation
boto_config = Config(
    region_name="us-east-1",
    read_timeout=180,
    retries={"max_attempts": 3, "mode": "standard"},
)

bedrock_client = boto3.client("bedrock-runtime", config=boto_config)

llm = ChatBedrockConverse(
    model="us.anthropic.claude-sonnet-5",
    client=bedrock_client
)


# 2. Define Pydantic Schemas for Deterministic Structured Outputs
class UseCaseContext(BaseModel):
    system_goal: str = Field(description="Concise summary of the primary objective.")
    key_constraints: List[str] = Field(
        description="Latency, budget, compliance, or scale constraints."
    )
    assumptions: List[str] = Field(
        description="Implicit technical or business assumptions."
    )


class RiskItem(BaseModel):
    id: str = Field(description="Risk identifier, e.g., R-01")
    category: Literal["Technical", "Security & Compliance", "Operational", "Cost"]
    description: str = Field(description="Clear statement of the risk and its trigger.")
    severity: Literal["Low", "Medium", "High", "Critical"]
    likelihood: Literal["Low", "Medium", "High"]
    mitigation_strategy: str = Field(
        description="Actionable engineering or process mitigation."
    )


class RiskAssessment(BaseModel):
    risks: List[RiskItem]


class TradeOffItem(BaseModel):
    decision_area: str = Field(
        description="e.g., Vector Store Selection, Sync vs Async Ingestion"
    )
    option_a: str = Field(description="First architectural approach and its benefits.")
    option_b: str = Field(
        description="Alternative architectural approach and its benefits."
    )
    what_we_sacrifice: str = Field(
        description="Explicit downside of choosing the recommended option."
    )
    recommendation: str = Field(
        description="Recommended choice tailored to the use case constraints."
    )


class TradeOffAnalysis(BaseModel):
    trade_offs: List[TradeOffItem]


# 3. Define LangGraph State
class DocumentState(TypedDict):
    use_case: str
    context: UseCaseContext | None
    risks: List[RiskItem]
    trade_offs: List[TradeOffItem]
    final_markdown: str


# 4. Define Graph Nodes
def extract_context(state: DocumentState) -> dict:
    structured_llm = llm.with_structured_output(UseCaseContext)
    prompt = (
        "Analyze the following use case and extract the core system goal, "
        "hard constraints, and implicit assumptions:\n\n"
        f"{state['use_case']}"
    )
    result = structured_llm.invoke(prompt)
    return {"context": result}


def analyze_risks(state: DocumentState) -> dict:
    structured_llm = llm.with_structured_output(RiskAssessment)
    ctx = state["context"]
    prompt = (
        "Based on this use case and extracted context, identify 4-6 high-impact "
        "engineering, security, operational, and cost risks.\n\n"
        f"Use Case: {state['use_case']}\n"
        f"Goal: {ctx.system_goal}\n"
        f"Constraints: {', '.join(ctx.key_constraints)}\n"
        f"Assumptions: {', '.join(ctx.assumptions)}"
    )
    result = structured_llm.invoke(prompt)
    return {"risks": result.risks}


def analyze_tradeoffs(state: DocumentState) -> dict:
    structured_llm = llm.with_structured_output(TradeOffAnalysis)
    ctx = state["context"]
    prompt = (
        "Identify 3-5 critical architectural trade-offs for this system. "
        "Be explicit about what is gained and what is sacrificed.\n\n"
        f"Use Case: {state['use_case']}\n"
        f"Goal: {ctx.system_goal}\n"
        f"Constraints: {', '.join(ctx.key_constraints)}"
    )
    result = structured_llm.invoke(prompt)
    return {"trade_offs": result.trade_offs}


def compile_document(state: DocumentState) -> dict:
    ctx = state["context"]
    lines = [
        "# Architecture Risk & Trade-Off Analysis",
        "",
        "## 1. Executive Context",
        f"**System Goal:** {ctx.system_goal}",
        "",
        "### Key Constraints",
        *[f"- {c}" for c in ctx.key_constraints],
        "",
        "### Core Assumptions",
        *[f"- {a}" for a in ctx.assumptions],
        "",
        "## 2. Risk Register",
        "| ID | Category | Severity | Likelihood | Risk Description | Mitigation Strategy |",
        "| :--- | :--- | :--- | :--- | :--- | :--- |",
    ]

    for r in state["risks"]:
        lines.append(
            f"| {r.id} | {r.category} | **{r.severity}** | {r.likelihood} | "
            f"{r.description} | {r.mitigation_strategy} |"
        )

    lines.extend(["", "## 3. Architectural Trade-Offs"])
    for idx, t in enumerate(state["trade_offs"], 1):
        lines.extend(
            [
                f"### 3.{idx} {t.decision_area}",
                f"- **Option A:** {t.option_a}",
                f"- **Option B:** {t.option_b}",
                f"- **Recommendation:** {t.recommendation}",
                f"- **Accepted Sacrifice:** {t.what_we_sacrifice}",
                "",
            ]
        )

    return {"final_markdown": "\n".join(lines)}


# 5. Build and Compile the StateGraph
builder = StateGraph(DocumentState)

builder.add_node("extract_context", extract_context)
builder.add_node("analyze_risks", analyze_risks)
builder.add_node("analyze_tradeoffs", analyze_tradeoffs)
builder.add_node("compile_document", compile_document)

# Fan-out after context extraction so risks and trade-offs run in parallel
builder.add_edge(START, "extract_context")
builder.add_edge("extract_context", "analyze_risks")
builder.add_edge("extract_context", "analyze_tradeoffs")
builder.add_edge("analyze_risks", "compile_document")
builder.add_edge("analyze_tradeoffs", "compile_document")
builder.add_edge("compile_document", END)

graph = builder.compile()


# 6. Example Execution
if __name__ == "__main__":
    sample_use_case = """
    Design a multi-tenant real-time fraud detection pipeline processing 5,000 payment events/sec with p99 inference latency under 40ms.
    constraints : Must run on AWS, support strict tenant data isolation, handle bursty traffic 5x normal load, and keep monthly infrastructure cost predictable.
    """

    initial_state: DocumentState = {
        "use_case": sample_use_case.strip(),
        "context": None,
        "risks": [],
        "trade_offs": [],
        "final_markdown": "",
    }

    output = graph.invoke(initial_state)
    print(output["final_markdown"])

"""

    Build a system allowing users to move data from AWS S3 buckets to on-premise desktop. The solution requires sub-2-second p95 query latency, 
    strict tenant data isolation, and automated compliance auditing. The file size vary from 1 kb to 100 GB and there are about 100+ users who requires this 
    capability 

    
    Build a multi-tenant RAG ingestion and query platform on AWS for enterprise Architecures. Documents contain PHI/PII,
    require sub-2-second p95 query latency, strict tenant data isolation, and automated compliance auditing. Monthly query volume is
    estimated at 5M queries with bursty ingestion of 50,000 PDFs per day.
"""