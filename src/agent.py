from operator import add
from typing import Annotated, Any, TypedDict

from langchain.agents import create_agent
from langchain_core.messages import (
    BaseMessage,
    ToolMessage,
)
from langchain_core.prompts import (
    ChatPromptTemplate,
    MessagesPlaceholder,
    SystemMessagePromptTemplate,
)
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, StateGraph
from langgraph.graph.message import add_messages
from pydantic import BaseModel

from prompts import (
    MEMORY_SUMMARY_PROMPT,
    get_chat_prompt_template,
    get_intent_classification_prompt,
)
from schemas import (
    AnswerResponse,
    CalculationResponse,
    SummarizationResponse,
    UpdateMemoryResponse,
    UserIntent,
)


class AgentState(TypedDict):
    """
    The agent state object
    """

    # Current conversation
    user_input: str | None
    messages: Annotated[list[BaseMessage], add_messages]

    # Intent and routing
    intent: UserIntent | None
    next_step: str

    # Memory and context
    conversation_summary: str
    active_documents: list[str] | None

    # Current task state
    current_response: dict[str, Any] | None
    tools_used: list[str]

    # Session management
    session_id: str | None
    user_id: str | None

    actions_taken: Annotated[list[str], add]


def invoke_react_agent(
    response_schema: type[BaseModel], messages: list[BaseMessage], llm, tools
) -> tuple[dict[str, Any], list[str]]:
    llm_with_tools = llm.bind_tools(tools)

    agent = create_agent(
        model=llm_with_tools,  # Use the bound model
        tools=tools,
        response_format=response_schema,
    )

    result = agent.invoke({"messages": messages})
    tools_used = [
        t.name for t in result.get("messages", []) if isinstance(t, ToolMessage)
    ]

    return result, tools_used


def classify_intent(state: AgentState, config: RunnableConfig) -> AgentState:
    """
    Classify user intent and update next_step. Also records that this
    function executed by appending "classify_intent" to actions_taken.
    """

    llm = config.get("configurable").get("llm")
    history = state.get("messages", [])
    user_input = state.get("user_input", "")

    structured_llm = llm.with_structured_output(UserIntent)
    prompt = get_intent_classification_prompt().format(
        conversation_history=history, user_input=user_input
    )
    intent = structured_llm.invoke(prompt)

    next_step = "qa"

    if intent.intent_type == "qa":
        next_step = "qa"
    elif intent.intent_type == "summarization":
        next_step = "summarization"
    elif intent.intent_type == "calculation":
        next_step = "calculation"

    return {
        "intent": intent,
        "next_step": next_step,
        "actions_taken": ["classify_intent"],
    }


def qa_agent(state: AgentState, config: RunnableConfig) -> AgentState:
    """
    Handle Q&A tasks and record the action.
    """
    llm = config.get("configurable").get("llm")
    tools = config.get("configurable").get("tools")

    prompt_template = get_chat_prompt_template("qa")

    messages = prompt_template.invoke({
        "input": state["user_input"],
        "chat_history": state.get("messages", []),
    }).to_messages()

    result, tools_used = invoke_react_agent(AnswerResponse, messages, llm, tools)

    return {
        "messages": result.get("messages", []),
        "actions_taken": ["qa_agent"],
        "current_response": result,
        "tools_used": tools_used,
        "next_step": "update_memory",
    }


def summarization_agent(state: AgentState, config: RunnableConfig) -> AgentState:
    """
    Handle summarization tasks and record the action.
    """

    llm = config.get("configurable").get("llm")
    tools = config.get("configurable").get("tools")

    prompt_template = get_chat_prompt_template("summarization")

    messages = prompt_template.invoke({
        "input": state["user_input"],
        "chat_history": state.get("messages", []),
    }).to_messages()

    result, tools_used = invoke_react_agent(SummarizationResponse, messages, llm, tools)

    return {
        "messages": result.get("messages", []),
        "actions_taken": ["summarization_agent"],
        "current_response": result,
        "tools_used": tools_used,
        "next_step": "update_memory",
    }


def calculation_agent(state: AgentState, config: RunnableConfig) -> AgentState:
    """
    Handle calculation tasks and record the action.
    """

    llm = config.get("configurable").get("llm")
    tools = config.get("configurable").get("tools")

    prompt_template = get_chat_prompt_template("calculation")

    messages = prompt_template.invoke({
        "input": state["user_input"],
        "chat_history": state.get("messages", []),
    }).to_messages()

    result, tools_used = invoke_react_agent(CalculationResponse, messages, llm, tools)

    return {
        "messages": result.get("messages", []),
        "actions_taken": ["calculation_agent"],
        "current_response": result,
        "tools_used": tools_used,
        "next_step": "update_memory",
    }


def update_memory(state: AgentState, config: RunnableConfig) -> AgentState:
    """
    Update conversation memory and record the action.
    """

    llm = config.get("configurable").get("llm")

    prompt_with_history = ChatPromptTemplate.from_messages([
        SystemMessagePromptTemplate.from_template(MEMORY_SUMMARY_PROMPT),
        MessagesPlaceholder("chat_history"),
    ]).invoke({
        "chat_history": state.get("messages", []),
    })

    structured_llm = llm.with_structured_output(UpdateMemoryResponse)

    response = structured_llm.invoke(prompt_with_history)
    return {
        "conversation_summary": response.summary,
        "active_documents": response.document_ids,
        "next_step": END,
    }


def should_continue(state: AgentState) -> str:
    """Router function"""
    return state.get("next_step", "end")


def create_workflow(llm, tools):
    """
    Creates the LangGraph agents.
    Compiles the workflow with an InMemorySaver checkpointer to persist state.
    """
    workflow = StateGraph(AgentState)

    workflow.add_node("classify_intent", classify_intent)
    workflow.add_node("qa", qa_agent)
    workflow.add_node("summarization", summarization_agent)
    workflow.add_node("calculation", calculation_agent)
    workflow.add_node("update_memory", update_memory)

    workflow.set_entry_point("classify_intent")
    workflow.add_conditional_edges(
        "classify_intent",
        should_continue,
        {
            "qa": "qa",
            "summarization": "summarization",
            "calculation": "calculation",
            "end": END,
        },
    )

    workflow.add_edge("qa", "update_memory")
    workflow.add_edge("summarization", "update_memory")
    workflow.add_edge("calculation", "update_memory")
    workflow.add_edge("update_memory", END)

    return workflow.compile(checkpointer=InMemorySaver())
