from langchain_ollama import ChatOllama

from agents.settings import (
    AGENT_MODEL,
    AGENT_BASE_URL,
    AGENT_TEMPERATURE,
    AGENT_CONTEXT_LENGTH,
    AGENT_MAX_OUTPUT_TOKENS,
)


def create_agent_llm():

    return ChatOllama(

        model=AGENT_MODEL,

        base_url=AGENT_BASE_URL,

        temperature=AGENT_TEMPERATURE,

        num_ctx=AGENT_CONTEXT_LENGTH,

        num_predict=AGENT_MAX_OUTPUT_TOKENS,

        reasoning=False,

        keep_alive="5m",
    )
