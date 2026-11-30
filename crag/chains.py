
from pydantic import BaseModel, Field
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq

from crag.config import LLM_MODEL


class DocEvalScore(BaseModel):
    score: float = Field(ge=0, le=1)
    reason: str


class KeepOrDrop(BaseModel):
    keep: bool = Field(
        description="True if the sentence helps answer the question"
    )


class WebQuery(BaseModel):
    query: str


def build_llm():
    return ChatGroq(
        model=LLM_MODEL,
        temperature=0,
    )


def build_chains(llm):

    # Explicit JSON mode instead of function/tool calling
    doc_eval_parser = llm.with_structured_output(
        DocEvalScore,
        method="json_mode"
    )

    filter_parser = llm.with_structured_output(
        KeepOrDrop,
        method="json_mode"
    )

    rewrite_parser = llm.with_structured_output(
        WebQuery,
        method="json_mode"
    )

    doc_eval_prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "Evaluate the relevance of the retrieved chunk "
            "for answering the question. Return a score between "
            "0 and 1 and a short reason. "
            "Return only valid JSON with keys score and reason."
        ),
        ("human", "Question: {question}\n\nChunk:\n{chunk}")
    ])

    doc_eval_chain = doc_eval_prompt | doc_eval_parser

    filter_prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "Determine whether the sentence is useful for answering "
            "the question. Return keep=true or keep=false. "
            "Return only valid JSON with the boolean key keep."
        ),
        ("human", "Question: {question}\n\nSentence:\n{sentence}")
    ])

    filter_chain = filter_prompt | filter_parser

    rewrite_prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "Rewrite the question into a concise web search query. "
            "Return only valid JSON with the string key query."
        ),
        ("human", "Question: {question}")
    ])

    rewrite_chain = rewrite_prompt | rewrite_parser

    answer_prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "Answer only using the provided context. "
            "If the answer is not supported, say you don't know."
        ),
        (
            "human",
            "Question: {question}\n\nContext:\n{refined_context}"
        )
    ])

    return (
        doc_eval_chain,
        filter_chain,
        rewrite_chain,
        answer_prompt
    )
