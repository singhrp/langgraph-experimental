from typing import Literal, TypedDict
from langgraph.graph import END, START, StateGraph


class NumberState(TypedDict):
  number: int
  result: str


def start_check_node(state: NumberState) -> dict:
  return {}


def zero_node(state: NumberState) -> dict:
  return {"result": "0 is Zero"}


def negative_node(state: NumberState) -> dict:
  return {"result": f"{state['number']} is Negative"}


def positive_check_node(state: NumberState) -> dict:
  return {}


def even_node(state: NumberState) -> dict:
  return {"result": f"{state['number']} is Positive & Even"}


def odd_node(state: NumberState) -> dict:
  return {"result": f"{state['number']} is Positive & Odd"}


def large_number_node(state: NumberState) -> dict:
  return {"result": f"{state['result']} (and > 100!)"}


def route_sign(
    state: NumberState,
) -> Literal["zero_node", "negative_node", "positive_check"]:
  if state["number"] == 0:
    return "zero_node"
  elif state["number"] < 0:
    return "negative_node"
  return "positive_check"


def route_odd_even(state: NumberState) -> Literal["even_node", "odd_node"]:
  return "even_node" if state["number"] % 2 == 0 else "odd_node"


def route_size(state: NumberState) -> Literal["large_number_node", "__end__"]:
  return "large_number_node" if state["number"] > 100 else "__end__"


builder = StateGraph(NumberState)

for name, fn in [
    ("start_check", start_check_node),
    ("zero_node", zero_node),
    ("negative_node", negative_node),
    ("positive_check", positive_check_node),
    ("even_node", even_node),
    ("odd_node", odd_node),
    ("large_number_node", large_number_node),
]:
  builder.add_node(name, fn)

builder.add_edge(START, "start_check")

builder.add_conditional_edges(
    "start_check",
    route_sign,
    {
        "zero_node": "zero_node",
        "negative_node": "negative_node",
        "positive_check": "positive_check",
    },
)

builder.add_conditional_edges(
    "positive_check",
    route_odd_even,
    {"even_node": "even_node", "odd_node": "odd_node"},
)

for node in ["even_node", "odd_node"]:
  builder.add_conditional_edges(
      node,
      route_size,
      {"large_number_node": "large_number_node", "__end__": END},
  )

builder.add_edge("zero_node", END)
builder.add_edge("negative_node", END)
builder.add_edge("large_number_node", END)

graph = builder.compile()

if __name__ == "__main__":
  for n in [0, -5, 42, 155]:
    print(graph.invoke({"number": n})["result"])
