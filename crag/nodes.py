import re
from typing import List

from langchain_core.documents import Document
from langchain_community.tools.tavily_search import TavilySearchResults

from crag.config import LOWER_TH, TAVILY_MAX_RESULTS
from crag.state import CRAGState


def decompose_to_sentences(text: str) -> List[str]:
    text = re.sub(r"\\s+", " ", text).strip()
    sentences = re.split(r"(?<=[.!?])\\s+", text)
    return [sentence.strip() for sentence in sentences if len(sentence.strip()) > 20]


def create_nodes(retriever, llm, chains):
    doc_eval_chain, filter_chain, rewrite_chain, answer_prompt = chains
    tavily = TavilySearchResults(max_results=TAVILY_MAX_RESULTS)

    def retrieve(state: CRAGState):
        return {"docs": retriever.invoke(state["question"])}

    def eval_each_doc_node(state: CRAGState):
        question = state["question"]
        scores = []
        good_docs = []

        for doc in state["docs"]:
            output = doc_eval_chain.invoke({
                "question": question,
                "chunk": doc.page_content,
            })
            scores.append(output.score)
            if output.score > LOWER_TH:
                good_docs.append(doc)

        if any(score > LOWER_TH for score in scores):
            return {
                "good_docs": good_docs,
                "verdict": "CORRECT",
                "reason": f"At least one retrieved chunk scored > {LOWER_TH}",
            }

        if scores and all(score < LOWER_TH for score in scores):
            return {
                "good_docs": [],
                "verdict": "INCORRECT",
                "reason": f"All retrieved chunks scored < {LOWER_TH}. No chunk was sufficient.",
            }

        return {
            "good_docs": good_docs,
            "verdict": "AMBIGIOUS",
            "reason": (
                f"No chunk scored > {LOWER_TH}, but at least one score was "
                f"equal to {LOWER_TH}. Mixed relevance signals."
            ),
        }

    def query_rewrite_node(state: CRAGState):
        output = rewrite_chain.invoke({"question": state["question"]})
        return {"web_query": output.query}

    def web_search_tool(state: CRAGState):
        query = state.get("web_query") or state["question"]
        results = tavily.invoke({"query": query})
        web_docs = []

        for result in results or []:
            title = result.get("title", "")
            url = result.get("url", "")
            content = result.get("content", "") or result.get("snippet", "")
            page_text = f"TITLE: {title}\\nURL: {url}\\nCONTENT: {content}"
            web_docs.append(
                Document(
                    page_content=page_text,
                    metadata={"url": url, "title": title},
                )
            )
        return {"web_docs": web_docs}

    def refine(state: CRAGState):
        question = state["question"]

        if state.get("verdict") == "CORRECT":
            docs_to_use = state["good_docs"]
        elif state.get("verdict") == "INCORRECT":
            docs_to_use = state["web_docs"]
        else: # AMBIGUOUS 
            docs_to_use = state["good_docs"] + state["web_docs"]

        context = "\\n\\n".join(doc.page_content for doc in docs_to_use).strip()
        strips = decompose_to_sentences(context)
        kept = []

        for sentence in strips:
            decision = filter_chain.invoke({
                "question": question,
                "sentence": sentence,
            })
            if decision.keep:
                kept.append(sentence)

        return {
            "strips": strips,
            "kept_strips": kept,
            "refined_context": "\\n".join(kept).strip(),
        }

    def generate(state: CRAGState):
        chain = answer_prompt | llm
        output = chain.invoke({
            "question": state["question"],
            "refined_context": state["refined_context"],
        })
        return {"answer": output}

    return {
        "retrieve": retrieve,
        "eval_each_doc_node": eval_each_doc_node,
        "query_rewrite_node": query_rewrite_node,
        "web_search_tool": web_search_tool,
        "refine": refine,
        "generate": generate,
    }


def route_after_eval(state: CRAGState) -> str:
    if state["verdict"] == "CORRECT":
        return "refine"
    return "query_rewrite_node"
