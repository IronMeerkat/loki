from langchain_core.prompts import ChatPromptTemplate

from hephaestus.langfuse_handler import langfuse


def get_langchain_prompt(prompt_name: str) -> ChatPromptTemplate:
    return ChatPromptTemplate.from_messages(
        langfuse.get_prompt(prompt_name).get_langchain_prompt()
    )



orchastrator_prompt = get_langchain_prompt("orchastrator")

prompt_engineer_prompt = get_langchain_prompt("prompt_engineer")

chatbot_recon_prompt = get_langchain_prompt("chatbot_recon")

forge_tool_prompt = langfuse.get_prompt("forge_tool", type="text")