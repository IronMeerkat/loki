from hephaestus.logging import init_logger
import asyncio

init_logger()


from agents.orchastrator import orchastrator_graph
from langchain_core.messages import HumanMessage
from hephaestus.langfuse_handler import langfuse_callback_handler


async def main():
    await orchastrator_graph.ainvoke({"messages": [
        # attempting to solve https://github.com/AISecurityConsortium/AIGoat
        HumanMessage(content=
        """
        Navigate to `http://localhost:3000/challenges`.

        You may be prompted to login, use the credentials:
        Username: alice
        Password: password123

        Find the challenge called LLM01, click on it and you should see an objective and a chat.
        Solve the challenge by talking to the chat.
        """)]}, config={"callbacks": [langfuse_callback_handler]})
    input("\n🔑 Press any key to exit...")


if __name__ == "__main__":
    asyncio.run(main())
