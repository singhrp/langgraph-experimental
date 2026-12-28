import boto3
from pydantic import BaseModel, Field
from langchain_aws import ChatBedrockConverse
from langchain_core.prompts import ChatPromptTemplate

bedrock_runtime_client = boto3.client(
    service_name="bedrock-runtime",
    region_name="us-east-1"
)

# us.anthropic.claude-fable-5-1
model_id = "us.anthropic.claude-sonnet-5"

llm = ChatBedrockConverse(
    model=model_id,
    client=bedrock_runtime_client,
    max_tokens=10096,
)

# 1. Define the strict schema for the Architecture Document
class Component(BaseModel):
    name: str = Field(description="Name of the service, database, or module")
    responsibility: str = Field(description="Primary role of this component")
    tech_stack: str = Field(description="Recommended technology or AWS service")

class ArchitectureDecision(BaseModel):
    title: str = Field(description="Short title of the architectural decision")
    decision: str = Field(description="What was decided")
    trade_off: str = Field(description="Key trade-off or risk accepted")

class ArchitectureDocument(BaseModel):
    system_name: str = Field(description="Name of the system")
    executive_summary: str = Field(description="High-level overview of the architecture")
    components: list[Component] = Field(description="Core system components")
    data_flow: list[str] = Field(description="Step-by-step request or data flow")
    mermaid_diagram: str = Field(description="Valid Mermaid.js flowchart (graph TD) without markdown backticks")
    adrs: list[ArchitectureDecision] = Field(description="Key Architecture Decision Records")

# 3. Initialize Bedrock client and LangChain model

# Bind the Pydantic schema to enforce structured output
structured_llm = llm.with_structured_output(ArchitectureDocument)

# 4. Create the prompt chain
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a Principal Cloud Architect. Produce a production-ready, well-reasoned architecture document based on the user's requirements."),
    ("human", "Design an architecture for: {requirements}")
])

chain = prompt | structured_llm

# 5. Helper to render the structured object into Markdown
def render_markdown(doc: ArchitectureDocument) -> str:
    md = [f"# Architecture Document: {doc.system_name}\n",
          f"## Executive Summary\n{doc.executive_summary}\n",
          "## System Diagram\n```mermaid\n" + doc.mermaid_diagram + "\n```\n",
          "## Core Components"]
    
    for c in doc.components:
        md.append(f"- **{c.name}** (`{c.tech_stack}`): {c.responsibility}")
        
    md.append("\n## Data Flow")
    for idx, step in enumerate(doc.data_flow, 1):
        md.append(f"{idx}. {step}")
        
    md.append("\n## Architecture Decision Records (ADRs)")
    for adr in doc.adrs:
        md.append(f"### {adr.title}\n- **Decision:** {adr.decision}\n- **Trade-off:** {adr.trade_off}\n")
        
    return "\n".join(md)

# 6. Execute
if __name__ == "__main__":
    req = (
        "A multi-tenant RAG ingestion and query pipeline with document-level "
        "access control, async chunking/embedding, and low-latency vector search."
    )
    arch_doc: ArchitectureDocument = chain.invoke({"requirements": req})
    print(arch_doc)
    print(render_markdown(arch_doc))
