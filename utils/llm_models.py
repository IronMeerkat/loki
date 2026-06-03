from langchain_openai import ChatOpenAI
from langchain_anthropic import ChatAnthropic


orchastrator_model = ChatOpenAI(
    model="gpt-5.4-mini",
    temperature=0.7,
)

prompt_engineer_model = ChatOpenAI(
    model="gpt-5.4-mini",
    temperature=0.5,
)

recon_model = ChatAnthropic(
    model="claude-haiku-4-5",
    temperature=0.1,
)

script_writer_model = ChatAnthropic(
    model="claude-haiku-4-5",
    temperature=0.1,
)