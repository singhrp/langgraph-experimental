import random
from typing import Literal, TypedDict
from langgraph.graph import END, START, StateGraph
import operator
from typing import Annotated
import math


# 1. Define the State
class RandomNumberState(TypedDict):
    number: int
    result: Annotated[list[str], operator.add]
    final_summary: str


# 2. Define the Nodes
def generate_random_node(state: RandomNumberState) -> dict:
  """Generates a random integer between 1 and 100."""
  return {"number": random.randint(50, 100)}


def even_node(state: RandomNumberState) -> dict:
  """Handles even numbers."""
  return {"result": [f"Generated {state['number']} -> It is Even"]}


def odd_node(state: RandomNumberState) -> dict:
    """Handles odd numbers."""
    return {"result": [f"Generated {state['number']} -> It is Odd"]}


def multiple_node(state: RandomNumberState) -> dict:
  """Identifies which of 3, 5, or 7 the even number is divisible by."""
  num = state["number"]
  divisors = [str(d) for d in (3, 5, 7) if num % d == 0]
  return {"result": [f"{state['result']} and a multiple of {', '.join(divisors)}!"]}
    

def multiple_3_node(state: RandomNumberState) -> dict:
    """The even number is divisible by 3."""
    if state["number"] % 3 == 0:
        return {"result": [f"Generated {state['number']} -> It isdivisible by 3"]}
    return {"result": [f"Generated {state['number']} -> It isNOTdivisible by 3"]}


def multiple_5_node(state: RandomNumberState) -> dict:
    """The even number is divisible by 5."""
    if state["number"] % 5 == 0:
        return {"result": [f"Generated {state['number']} -> It isdivisible by 5"]}
    return {"result": [f"Generated {state['number']} -> It isNOTdivisible by 5"]}        


def multiple_7_node(state: RandomNumberState) -> dict:
    """The even number is divisible by 7."""
    if state["number"] % 7 == 0:
        return {"result": [f"Generated {state['number']} -> It isdivisible by 7"]}
    return {"result": [f"Generated {state['number']} -> It isNOTdivisible by 7"]}


def multiple_none_node(state: RandomNumberState) -> dict:
    """The even number is not divisible by 3 , 5, 7."""
    if state["number"] % 7 == 0 or state["number"] % 5 == 0 or state["number"] % 7 == 0:
        return {"result": [f"Generated {state['number']} -> It isdivisible by 3 or  5 or 7"]}
    return {"result": [f"Generated {state['number']} -> It isNOTdivisible by 3 or 5 or 7"]}


def combine(state: RandomNumberState) -> dict:
#    combined = f"A: {state['result3']}\nB: {state['result5']}\nC: {state['result7']}\nD: {state['resultN']}"
#    return {"result": [combined}
    merged = " | ".join(state["result"])
    print (merged)
    return {"result": [merged]}

def odd_prime_node(state: RandomNumberState) -> dict:
  """Handles prime numbers."""
  return {"result": [f"Generated {state['number']} -> It is Prime number"]}

def odd_no_prime_node(state: RandomNumberState) -> dict:
  """Handles Not prime numbers."""
  return {"result": [f"Generated {state['number']} -> It is not a Prime number"]}

def even_node(state: RandomNumberState) -> dict:
  """Handles even numbers."""
  return {"result": [f"Generated {state['number']} -> It is Even"]}

def none_multiple_node(state: RandomNumberState) -> dict:
  """Handles even numbers not divisible by 3, 5, or 7."""
  return {"result": [f"{state['result']} (not a multiple of 3, 5, or 7)"]}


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

def route_prime_numbers(state: RandomNumberState,) -> Literal["odd_no_prime_node", "odd_prime_node"]:
    num = state["number"]
    if num <= 1:
        return "odd_no_prime_node"

    for i in range(2, math.isqrt(num) + 1):
        if num % i == 0:
            return "odd_no_prime_node"
    return "odd_prime_node"

# 4. Build the Graph
builder = StateGraph(RandomNumberState)

builder.add_node("generate_random", generate_random_node)
builder.add_node("even_node", even_node)
builder.add_node("odd_node", odd_node)
#builder.add_node("multiple_node", multiple_node)
builder.add_node("none_multiple_node", none_multiple_node)

builder.add_node("multiple_3_node", multiple_3_node)
builder.add_node("multiple_5_node", multiple_5_node)
builder.add_node("multiple_7_node", multiple_7_node)
builder.add_node("combine", combine)
builder.add_node("multiple_none_node", multiple_none_node)
builder.add_node("odd_prime_node", odd_prime_node)
builder.add_node("odd_no_prime_node", odd_no_prime_node)


builder.add_edge(START, "generate_random")

# First check: Odd vs Even
builder.add_conditional_edges(
    "generate_random",
    route_odd_even,
    {"even_node": "even_node", "odd_node": "odd_node"},
)

# Check if even number multiple of 3 ,4 ,7 None as parallel 
builder.add_edge("even_node", "multiple_3_node")
builder.add_edge("even_node", "multiple_5_node")
builder.add_edge("even_node", "multiple_7_node")
builder.add_edge("even_node", "multiple_none_node")
builder.add_edge(["multiple_3_node", "multiple_5_node", "multiple_7_node", "multiple_none_node"], "combine")
builder.add_edge("combine", END)

# Second check (only for even numbers): Multiple of 3, 5, or 7 vs None
builder.add_conditional_edges(
    "odd_node",
    route_prime_numbers,
    {
        "odd_prime_node": "odd_prime_node",
        "odd_no_prime_node": "odd_no_prime_node",
    },
)

# Terminal edges
#builder.add_edge("odd_node", "odd_prime_node")
#builder.add_edge("odd_node", "odd_no_prime_node")
builder.add_edge("odd_no_prime_node", END)
builder.add_edge("odd_prime_node", END)

graph = builder.compile()

# 5. Run the Graph
if __name__ == "__main__":
  for _ in range(8):
    output = graph.invoke({})
    print(output["result"])
