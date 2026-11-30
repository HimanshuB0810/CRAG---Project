from langgraph.graph import START, END, StateGraph

from crag.chains import build_chains
from crag.nodes import create_nodes, route_after_eval
from crag.state import CRAGState


def build_crag_graph(retriever, llm):
    """Construct and compile the CRAG LangGraph for a supplied retriever and LLM."""
    chains = build_chains(llm)
    nodes = create_nodes(retriever, llm, chains)

    graph = StateGraph(CRAGState)
    for name, node in nodes.items():
        graph.add_node(name, node)

    graph.add_edge(START, "retrieve")
    graph.add_edge("retrieve", "eval_each_doc_node")
    graph.add_conditional_edges(
        "eval_each_doc_node",
        route_after_eval,
        {
            "refine": "refine",
            "query_rewrite_node": "query_rewrite_node",
        },
    )
    graph.add_edge("query_rewrite_node", "web_search_tool")
    graph.add_edge("web_search_tool", "refine")
    graph.add_edge("refine", "generate")
    graph.add_edge("generate", END)

    return graph.compile()
