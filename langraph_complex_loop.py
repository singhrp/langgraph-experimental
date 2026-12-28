import random
from typing import Literal, TypedDict
from langgraph.graph import END, START, StateGraph


# 1. Define the State
class RandomNumberState(TypedDict):
  number: int
  result: str


# 2. Define the Nodes
def generate_random_node(state: RandomNumberState) -> dict:
  """Generates a random integer between 1 and 100."""
  return {"number": random.randint(1, 100)}


def even_node(state: RandomNumberState) -> dict:
  """Handles even numbers."""
  return {"result": f"Generated {state['number']} -> It is Even"}


def odd_node(state: RandomNumberState) -> dict:
  """Handles odd numbers."""
  return {"result": f"Generated {state['number']} -> It is Odd"}


def multiple_node(state: RandomNumberState) -> dict:
  """Identifies which of 3, 5, or 7 the even number is divisible by."""
  num = state["number"]
  divisors = [str(d) for d in (3, 5, 7) if num % d == 0]
  return {"result": f"{state['result']} and a multiple of {', '.join(divisors)}!"}


def none_multiple_node(state: RandomNumberState) -> dict:
  """Handles even numbers not divisible by 3, 5, or 7."""
  return {"result": f"{state['result']} (not a multiple of 3, 5, or 7)"}


# 3. Define the Conditional Routing Functions
def route_odd_even(state: RandomNumberState) -> Literal["even_node", "odd_node"]:
  return "even_node" if state["number"] % 2 == 0 else "odd_node"


def route_multiples(
    state: RandomNumberState,
) -> Literal["multiple_node", "none_multiple_node"]:
  num = state["number"]
  if num % 3 == 0 or num % 5 == 0 or num % 7 == 0:
    return "multiple_node"
  return "none_multiple_node"


# 4. Build the Graph
builder = StateGraph(RandomNumberState)

builder.add_node("generate_random", generate_random_node)
builder.add_node("even_node", even_node)
builder.add_node("odd_node", odd_node)
builder.add_node("multiple_node", multiple_node)
builder.add_node("none_multiple_node", none_multiple_node)

builder.add_edge(START, "generate_random")

# First check: Odd vs Even
builder.add_conditional_edges(
    "generate_random",
    route_odd_even,
    {"even_node": "even_node", "odd_node": "odd_node"},
)

# Second check (only for even numbers): Multiple of 3, 5, or 7 vs None
builder.add_conditional_edges(
    "even_node",
    route_multiples,
    {
        "multiple_node": "multiple_node",
        "none_multiple_node": "none_multiple_node",
    },
)

# Terminal edges
builder.add_edge("odd_node", END)
builder.add_edge("multiple_node", END)
builder.add_edge("none_multiple_node", END)

graph = builder.compile()

# 5. Run the Graph
if __name__ == "__main__":
  for _ in range(8):
    output = graph.invoke({})
    print(output["result"])
