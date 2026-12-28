# https://github.com/aws-samples/langgraph-agents-with-amazon-bedrock/blob/main/Lab_1/Lab_1.ipynb

from typing import TypedDict
import boto3
from langchain_aws import ChatBedrockConverse
from langgraph.graph import START, StateGraph,END
from langchain_community.document_loaders import WebBaseLoader
from langchain_core.messages import HumanMessage


bedrock_client = boto3.client("bedrock-runtime", region_name="us-east-1")
llm = ChatBedrockConverse(
    model="us.anthropic.claude-sonnet-5",
    client=bedrock_client
)


# 1. Define the Graph State
class SummaryState(TypedDict):
    url: str
    page_content: str
    summary: str


# 2. Define the Nodes
def fetch_webpage(state: SummaryState) -> dict:
    """Scrapes text content from the provided URL."""
    loader = WebBaseLoader(state["url"])
    docs = loader.load()

    # Combine text if multiple documents are returned
    full_text = "\n\n".join(doc.page_content for doc in docs)
    return {"page_content": full_text}


def summarize_content(state: SummaryState) -> dict:
    """Passes the scraped text to Amazon Bedrock for summarization."""
    prompt = (
        "Provide a clear, concise summary of the following webpage content. "
        "Highlight the key takeaways using bullet points:\n\n"
        f"{state['page_content']}"
    )

    response = llm.invoke([HumanMessage(content=prompt)])
    return {"summary": response.content}


# 4. Build and Compile the Graph
workflow = StateGraph(SummaryState)

workflow.add_node("fetch_webpage", fetch_webpage)
workflow.add_node("summarize_content", summarize_content)

workflow.add_edge(START, "fetch_webpage")
workflow.add_edge("fetch_webpage", "summarize_content")
workflow.add_edge("summarize_content", END)

app = workflow.compile()

# 5. Execute the Graph
if __name__ == "__main__":
    result = app.invoke({"url": "https://amazon.com"})
    print(result["summary"])

