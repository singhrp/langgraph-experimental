# https://github.com/aws-samples/langgraph-agents-with-amazon-bedrock/blob/main/Lab_1/Lab_1.ipynb

from typing import TypedDict
import boto3
from langchain_aws import ChatBedrockConverse
from langgraph.graph import START, StateGraph, END
import re
from pathlib import Path

bedrock_client = boto3.client("bedrock-runtime", region_name="us-east-1")
llm = ChatBedrockConverse(
    model="us.anthropic.claude-sonnet-5",
    client=bedrock_client
)


class DocReasoningState(TypedDict):
    file_path: str
    question: str
    doc_format: str
    doc_name: str
    doc_bytes: bytes
    reasoning_draft: str
    verification_notes: str
    answer: str


def _document_block(state: DocReasoningState) -> dict:
    """Build a Bedrock Converse document block from state bytes."""
    return {
        "type": "document",
        "document": {
            "format": state["doc_format"],
            "name": state["doc_name"],
            "source": {"bytes": state["doc_bytes"]},
        },
    }


def load_document(state: DocReasoningState) -> dict:
    path = Path(state["file_path"])
    if not path.is_file():
        raise FileNotFoundError(f"Document not found: {path}")

    # Bedrock Converse formats include: pdf, csv, doc, docx, xls, xlsx, html, txt, md
    ext = path.suffix.lstrip(".").lower() or "txt"
    safe_name = re.sub(r"[^a-zA-Z0-9_-]+", "-", path.stem).strip("-") or "document"

    return {
        "doc_format": ext,
        "doc_name": safe_name[:200],
        "doc_bytes": path.read_bytes(),
    }


def reason_over_doc(state: DocReasoningState) -> dict:
    response = llm.invoke([
        {
            "role": "system",
            "content": (
                "You are a careful document analyst. Read the attached document "
                "and answer the user's question through explicit step-by-step "
                "reasoning. Cite specific sections, figures, or quotes from the "
                "document before drawing conclusions."
            ),
        },
        {
            "role": "user",
            "content": [
                _document_block(state),
                {
                    "type": "text",
                    "text": (
                        f"Question: {state['question']}\n\n"
                        "Provide your step-by-step reasoning and draft conclusion."
                    ),
                },
            ],
        },
    ])
    return {"reasoning_draft": response.text}


def verify_reasoning(state: DocReasoningState) -> dict:
    response = llm.invoke([
        {
            "role": "system",
            "content": (
                "You are a strict fact-checker and logic auditor. Review the "
                "draft reasoning against the attached document. Verify that every "
                "claim and calculation is supported by the text, identify any "
                "ambiguities or unsupported inferences, and note what must be "
                "corrected."
            ),
        },
        {
            "role": "user",
            "content": [
                _document_block(state),
                {
                    "type": "text",
                    "text": (
                        f"Question: {state['question']}\n\n"
                        f"Draft Reasoning:\n{state['reasoning_draft']}"
                    ),
                },
            ],
        },
    ])
    return {"verification_notes": response.text}


def final_answer(state: DocReasoningState) -> dict:
    response = llm.invoke([
        {
            "role": "system",
            "content": (
                "Produce a clear, accurate final response answering the user's "
                "question based strictly on the document, using the verified "
                "reasoning and resolving every issue raised in the audit."
            ),
        },
        {
            "role": "user",
            "content": [
                _document_block(state),
                {
                    "type": "text",
                    "text": (
                        f"Question: {state['question']}\n\n"
                        f"Reasoning Draft:\n{state['reasoning_draft']}\n\n"
                        f"Verification Notes:\n{state['verification_notes']}"
                    ),
                },
            ],
        },
    ])
    return {"answer": response.text}


def build_graph():
    builder = StateGraph(DocReasoningState)

    builder.add_node("load_document", load_document)
    builder.add_node("reason_over_doc", reason_over_doc)
    builder.add_node("verify_reasoning", verify_reasoning)
    builder.add_node("final_answer", final_answer)

    builder.add_edge(START, "load_document")
    builder.add_edge("load_document", "reason_over_doc")
    builder.add_edge("reason_over_doc", "verify_reasoning")
    builder.add_edge("verify_reasoning", "final_answer")
    builder.add_edge("final_answer", END)

    return builder.compile()


if __name__ == "__main__":
    graph = build_graph()
    result = graph.invoke({
        "file_path": "SampleFile.txt",
        "question": (
            "What are the main risks or trade-offs mentioned in this document, "
            "and how do they connect to the proposed recommendations?. Add the NIST controls required that provide guidance for risk"
        ),
    })

    print("=== REASONING DRAFT ===")
    print(result["reasoning_draft"])
    print("\n=== VERIFICATION NOTES ===")
    print(result["verification_notes"])
    print("\n=== FINAL ANSWER ===")
    print(result["answer"])