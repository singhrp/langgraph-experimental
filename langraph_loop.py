from typing import List, Literal, Optional, TypedDict
from langgraph.graph import END, START, StateGraph


# 1. Define the State
class MaxNumberState(TypedDict):
  numbers: List[int]
  index: int
  largest: Optional[int]


# 2. Define the Nodes
def init_node(state: MaxNumberState) -> dict:
  """Initializes the index and sets the first item as the current largest."""
  if not state["numbers"]:
    return {"index": 0, "largest": None}
  return {"index": 1, "largest": state["numbers"][0]}


def compare_node(state: MaxNumberState) -> dict:
  """Compares the current number against the largest found so far."""
  idx = state["index"]
  current_num = state["numbers"][idx]
  current_largest = state["largest"]

  new_largest = (
      current_num if current_num > current_largest else current_largest
  )

  return {"largest": new_largest, "index": idx + 1}


# 3. Define the Conditional Loop Router
def should_continue(state: MaxNumberState) -> Literal["compare_node", "__end__"]:
  """Continues looping until all numbers in the list have been checked."""
  if state["index"] < len(state["numbers"]):
    return "compare_node"
  return "__end__"


# 4. Build the Graph
builder = StateGraph(MaxNumberState)

builder.add_node("init_node", init_node)
builder.add_node("compare_node", compare_node)

builder.add_edge(START, "init_node")

# Check after initialization if there are more elements to compare
builder.add_conditional_edges(
    "init_node",
    should_continue,
    {"compare_node": "compare_node", "__end__": END},
)

# Loop back to compare_node until the end of the list is reached
builder.add_conditional_edges(
    "compare_node",
    should_continue,
    {"compare_node": "compare_node", "__end__": END},
)

graph = builder.compile()

# 5. Run the Graph
if __name__ == "__main__":
  sample_list = [14, 89, 3, 102, 47, 65]
  result = graph.invoke({"numbers": sample_list})
  print(f"List: {sample_list}")
  print(f"Largest Number: {result['largest']}")  # Output: 102
