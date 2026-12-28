# https://github.com/aws-samples/langgraph-agents-with-amazon-bedrock/blob/main/Lab_1/Lab_1.ipynb

import os
import re
from typing import TypedDict, List, Literal, Optional
from pydantic import BaseModel, Field
from langgraph.graph import StateGraph, END
from langchain_aws import ChatBedrockConverse
import boto3

bedrock_client = boto3.client("bedrock-runtime", region_name="us-east-1")
llm = ChatBedrockConverse(
    model="us.anthropic.claude-sonnet-5",
    client=bedrock_client
)

# 1. Define the Graph State
class AlertState(TypedDict):
    raw_alert: str
    extracted_ips: List[str]
    threat_intel: dict
    severity: Literal["Low", "Medium", "High", "Critical"]
    analysis_summary: str
    recommended_action: str
    status: str


# 2. Define Structured Output for LLM Triage
class TriageDecision(BaseModel):
    severity: Literal["Low", "Medium", "High", "Critical"] = Field(
        description="The assessed severity level of the security alert."
    )
    analysis_summary: str = Field(
        description="A concise technical summary of what the alert and threat intel indicate."
    )
    recommended_action: str = Field(
        description="Specific defensive containment or remediation steps."
    )

# 3. Define Graph Nodes
def extract_iocs_node(state: AlertState) -> dict:
    """Extracts IPv4 addresses from the raw alert log."""
    raw_text = state["raw_alert"]
    ip_pattern = r"\b(?:[0-9]{1,3}\.){3}[0-9]{1,3}\b"
    found_ips = list(set(re.findall(ip_pattern, raw_text)))
    return {"extracted_ips": found_ips}


def enrich_threat_intel_node(state: AlertState) -> dict:
    """Simulates querying a Threat Intelligence Platform (TIP) for extracted IPs."""
    # In production, replace this mock lookup with calls to VirusTotal, AbuseIPDB, etc.
    mock_tip_database = {
        "198.51.100.42": {"reputation": "Malicious", "tags": ["C2", "XYZStrike"], "confidence": 95},
        "203.0.113.10": {"reputation": "Suspicious", "tags": ["Scanner"], "confidence": 60},
    }
    
    intel_results = {}
    for ip in state["extracted_ips"]:
        intel_results[ip] = mock_tip_database.get(
            ip, {"reputation": "Clean/Unknown", "tags": [], "confidence": 0}
        )
    return {"threat_intel": intel_results}

def triage_analysis_node(state: AlertState) -> dict:
    """Uses an LLM to analyze the alert context alongside threat intel."""
    structured_llm = llm.with_structured_output(TriageDecision)
    
    prompt = f"""
    You are a Senior SOC Analyst. Analyze the following security alert and threat intelligence enrichment.
    Determine the severity, summarize the findings, and recommend defensive actions.
    
    Raw Alert:
    {state['raw_alert']}
    
    Threat Intelligence Data:
    {state['threat_intel']}
    """
    
    decision: TriageDecision = structured_llm.invoke(prompt)
    return {
        "severity": decision.severity,
        "analysis_summary": decision.analysis_summary,
        "recommended_action": decision.recommended_action,
    }

def escalate_incident_node(state: AlertState) -> dict:
    """Prepares high-severity incidents for SOC analyst review and containment approval."""
    # In production, this would trigger a PagerDuty alert, Jira ticket, or Slack approval workflow
    return {"status": "ESCALATED_FOR_CONTAINMENT_APPROVAL"}

def log_and_close_node(state: AlertState) -> dict:
    """Logs low-risk events to the SIEM for record-keeping."""
    return {"status": "LOGGED_TO_SIEM_AUTO_CLOSED"}

# 4. Define Conditional Routing Logic
def route_by_severity(state: AlertState) -> Literal["escalate", "log_close"]:
    if state["severity"] in ["High", "Critical"]:
        return "escalate"
    return "log_close"

# 5. Build and Compile the Graph
workflow = StateGraph(AlertState)

# Add nodes
workflow.add_node("extract_iocs", extract_iocs_node)
workflow.add_node("enrich_intel", enrich_threat_intel_node)
workflow.add_node("triage_analysis", triage_analysis_node)
workflow.add_node("escalate", escalate_incident_node)
workflow.add_node("log_close", log_and_close_node)

# Define edges
workflow.set_entry_point("extract_iocs")
workflow.add_edge("extract_iocs", "enrich_intel")
workflow.add_edge("enrich_intel", "triage_analysis")

# Add conditional routing after triage
workflow.add_conditional_edges(
    "triage_analysis",
    route_by_severity,
    {
        "escalate": "escalate",
        "log_close": "log_close",
    }
)

workflow.add_edge("escalate", END)
workflow.add_edge("log_close", END)

# Compile the application
soc_triage_app = workflow.compile()

# 6. Example Execution
if __name__ == "__main__":
    sample_alert = (
        "IDS Alert: Outbound connection detected from internal host 10.0.15.23 "
        "to external IP 198.51.100.42 over port 443. Unusual beacon interval observed."
    )
    
    initial_state = {
        "raw_alert": sample_alert,
        "extracted_ips": [],
        "threat_intel": {},
        "severity": "Low",
        "analysis_summary": "",
        "recommended_action": "",
        "status": "NEW"
    }
    
    final_state = soc_triage_app.invoke(initial_state)
    
    print("=== SOC Triage Report ===")
    print(f"Status:      {final_state['status']}")
    print(f"Severity:    {final_state['severity']}")
    print(f"IoCs Found:  {final_state['extracted_ips']}")
    print(f"Summary:     {final_state['analysis_summary']}")
    print(f"Next Steps:  {final_state['recommended_action']}")
