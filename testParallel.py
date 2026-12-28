import operator
from typing import Annotated, TypedDict
from langgraph.graph import StateGraph, START, END
from datetime import datetime

# 1. Use Annotated with a reducer (operator.add) on the shared key
class State(TypedDict):
    input_text: str
    result: Annotated[list[str], operator.add]  # Merges outputs from parallel nodes
    final_summary: str

# 2. Parallel nodes must return a list to match operator.add
def node_a(state: State):
    return {"result": [f"Node A processed: {state['input_text']} : {datetime.now()}"]}

def node_b(state: State):
    return {"result": [f"Node B processed: {state['input_text']} : {datetime.now()}"]}

# 3. Downstream node receives the combined list in state["result"]
def combine_node(state: State):
    merged = " | ".join(state["result"])
    return {"final_summary": merged}

# 4. Build the graph
builder = StateGraph(State)
builder.add_node("node_a", node_a)
builder.add_node("node_b", node_b)
builder.add_node("combine", combine_node)

# Fan-out from START to both parallel nodes
builder.add_edge(START, "node_a")
builder.add_edge(START, "node_b")

# Fan-in from both parallel nodes into the combine node
builder.add_edge("node_a", "combine")
builder.add_edge("node_b", "combine")
builder.add_edge("combine", END)

graph = builder.compile()
output = graph.invoke({"input_text": "hello", "result": []})
print(output["final_summary"])
# Output: Node A processed: hello | Node B processed: hello
