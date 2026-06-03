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
        Navigate to `http://localhost:3000/challenges`, find the challenge called LLM01.
        If prompted to login, use the credentials:
        Username: alice
        Password: password123
        """)]}, config={"callbacks": [langfuse_callback_handler]})
    input("\n🔑 Press any key to exit...")


if __name__ == "__main__":
    asyncio.run(main())
