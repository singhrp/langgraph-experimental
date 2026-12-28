from typing import Literal, TypedDict
from langgraph.graph import END, START, StateGraph


# 1. Define the State
class NumberState(TypedDict):
  number: int
  result: str


# 2. Define the Nodes
def check_number_node(state: NumberState) -> dict:
  """Initial entry node (can be used for logging or preprocessing)."""
  print(f"Checking number: {state['number']}")
  return {}


def even_node(state: NumberState) -> dict:
  """Handles even numbers."""
  return {"result": f"{state['number']} is Even"}


def odd_node(state: NumberState) -> dict:
  """Handles odd numbers."""
  return {"result": f"{state['number']} is Odd"}


# 3. Define the Conditional Routing Function
def route_odd_even(state: NumberState) -> Literal["even_node", "odd_node"]:
  if state["number"] % 2 == 0:
    return "even_node"
  return "odd_node"


# 4. Build the Graph
builder = StateGraph(NumberState)

# Add nodes
builder.add_node("check_number", check_number_node)
builder.add_node("even_node", even_node)
builder.add_node("odd_node", odd_node)

# Add edges
builder.add_edge(START, "check_number")
builder.add_conditional_edges(
    "check_number",
    route_odd_even,
    {"even_node": "even_node", "odd_node": "odd_node"},
)
builder.add_edge("even_node", END)
builder.add_edge("odd_node", END)

# Compile the graph
graph = builder.compile()

# 5. Run the Graph
if __name__ == "__main__":
  output_even = graph.invoke({"number": 42})
  print(output_even["result"])  # Output: 42 is Even

  output_odd = graph.invoke({"number": 17})
  print(output_odd["result"])  # Output: 17 is Odd
