from dotenv import load_dotenv
from langchain_core.tools import tool
from langchain_core.messages import SystemMessage
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import StateGraph, MessagesState, START
from langgraph.prebuilt import ToolNode, tools_condition

load_dotenv()

INDEX_DIR = "faiss_index"
_retriever = None


def get_retriever():
    global _retriever
    if _retriever is None:
        embeddings = HuggingFaceEmbeddings(
            model_name="BAAI/bge-m3",
            encode_kwargs={"normalize_embeddings": True},
        )
        vectorstore = FAISS.load_local(
            INDEX_DIR, embeddings, allow_dangerous_deserialization=True
        )
        _retriever = vectorstore.as_retriever(search_kwargs={"k": 4})
    return _retriever


@tool
def search_financial_docs(query: str) -> str:
    """Search Vietnamese financial documents, policies, and fee schedules."""
    retriever = get_retriever()
    docs = retriever.invoke(query)
    if not docs:
        return "No relevant documents found."

    results = []
    for i, doc in enumerate(docs, 1):
        source = doc.metadata.get("source", "unknown")
        page = doc.metadata.get("page", "?")
        results.append(f"[{i}] (Source: {source}, Page: {page})\n{doc.page_content}")
    return "\n\n".join(results)


@tool
def calculate_compound_interest(
    principal: float, annual_rate_percent: float, years: float
) -> str:
    """Calculate compound interest given principal (VND), annual rate (%), and duration (years)."""
    amount = principal * ((1 + (annual_rate_percent / 100)) ** years)
    profit = amount - principal
    return (
        f"Total after {years} years: {amount:,.0f} VND "
        f"(Interest earned: {profit:,.0f} VND)"
    )


def build_agent():
    tools = [search_financial_docs, calculate_compound_interest]
    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0)
    llm_with_tools = llm.bind_tools(tools)

    system_prompt = SystemMessage(
        content=(
            "You are FinGuide, a helpful Vietnamese financial AI assistant. "
            "Always call `search_financial_docs` to verify policy or fee questions before answering. "
            "Use `calculate_compound_interest` for savings and interest calculations. "
            "Cite retrieved sources and never fabricate facts outside the context."
        )
    )

    def agent_node(state: MessagesState):
        messages = [system_prompt] + state["messages"]
        response = llm_with_tools.invoke(messages)
        return {"messages": [response]}

    graph = StateGraph(MessagesState)
    graph.add_node("agent", agent_node)
    graph.add_node("tools", ToolNode(tools))
    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", tools_condition)
    graph.add_edge("tools", "agent")

    return graph.compile()