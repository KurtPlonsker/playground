import json

import langchain.chat_models
from langchain.agents import create_agent
from langchain_core.messages import HumanMessage
from langchain_core.runnables import RunnableConfig
from langgraph.constants import END, START
from langgraph.graph import StateGraph
from langgraph.graph.state import CompiledStateGraph
from loguru import logger
from pydantic import BaseModel, Field

NODE_GREET = "greet"
NODE_NAME_FACT = "name_fa ct"


# Request model classes
class GreetRequest(BaseModel):
    name: str = Field(description="The name of the person to greet")


class NameFactRequest(BaseModel):
    name: str = Field(description="The name to provide a fact about")


# Response model classes
class GreetResponse(BaseModel):
    greeting: str | None = Field(default=None, description="The greeting message")
    error: str | None = Field(default=None, description="Error message if greeting could not be generated")


class NameFactResponse(BaseModel):
    fact: str | None = Field(default=None, description="An interesting fact about the name")
    error: str | None = Field(default=None, description="Error message if fact could not be generated")


# Request format schemas (generated from Pydantic models)
GREET_REQUEST_SCHEMA = json.dumps(GreetRequest.model_json_schema(), indent=2)
NAME_FACT_REQUEST_SCHEMA = json.dumps(NameFactRequest.model_json_schema(), indent=2)

# Response format schemas (generated from Pydantic models)
GREET_RESPONSE_SCHEMA = json.dumps(GreetResponse.model_json_schema(), indent=2)
NAME_FACT_RESPONSE_SCHEMA = json.dumps(NameFactResponse.model_json_schema(), indent=2)

# System prompt templates
GREET_SYSTEM_PROMPT = f"""You are a friendly greeting agent.

You receive requests in the form of:
```
{GREET_REQUEST_SCHEMA}
```

Your purpose is to generate a warm, friendly greeting for the person with the given name.

Keep the greeting simple and welcoming, such as "Hello [name]!" or "Hi [name], it's great to meet you!"

Respond ONLY with a json object response. DO NOT SAY ANYTHING ELSE IN YOUR RESPONSE.
Respond with the format of:
{GREET_RESPONSE_SCHEMA}"""

NAME_FACT_SYSTEM_PROMPT = f"""You are an agent that provides interesting facts about names.

You receive requests in the form of:
```
{NAME_FACT_REQUEST_SCHEMA}
```

Your purpose is to provide an interesting, random fact about the given name. This could include:
- Origin and meaning of the name
- Famous people with that name
- Historical significance
- Cultural variations
- Popularity trends

Be creative and interesting, but keep the fact concise (1-2 sentences).

Respond ONLY with a json object response. DO NOT SAY ANYTHING ELSE IN YOUR RESPONSE.
Respond with the format of:
{NAME_FACT_RESPONSE_SCHEMA}"""


class State(BaseModel):
    name: str = Field(description="The name of the person")
    greeting: str | None = Field(default=None, description="The greeting message")
    fact: str | None = Field(default=None, description="An interesting fact about the name")
    message: str | None = Field(default=None, description="The complete message with greeting and fact")


class Context(BaseModel):
    """Context schema for the graph execution"""

    pass


class Input(BaseModel):
    name: str = Field(description="The name of the person")


class Output(BaseModel):
    message: str | None = Field(default=None, description="The complete message with greeting and fact")


class GreetingGraphBuilder:
    def __init__(self, llm: langchain.chat_models.BaseChatModel):
        self.llm = llm

        self.greet_agent = create_agent(
            self.llm,
            tools=[],
            system_prompt=GREET_SYSTEM_PROMPT,
            response_format=GreetResponse,
        )

        self.name_fact_agent = create_agent(
            self.llm,
            tools=[],
            system_prompt=NAME_FACT_SYSTEM_PROMPT,
            response_format=NameFactResponse,
        )

    def compile(self) -> CompiledStateGraph[State, Context, Input, Output]:
        builder = StateGraph(
            State,
            context_schema=Context,
            input_schema=Input,
            output_schema=Output,
        )

        builder.add_node(NODE_GREET, self.__node_greet)
        builder.add_node(NODE_NAME_FACT, self.__node_name_fact)

        builder.add_edge(START, NODE_GREET)
        builder.add_edge(NODE_GREET, NODE_NAME_FACT)
        builder.add_edge(NODE_NAME_FACT, END)

        return builder.compile()


    async def __node_greet(self, state: State):
        request = GreetRequest(
            name=state.name,
        )

        input_dict = {"messages": [HumanMessage(content=request.model_dump_json())]}
        agent_response = await self.greet_agent.ainvoke(input_dict, config=RunnableConfig(recursion_limit=100))
        response: GreetResponse = agent_response["structured_response"]

        if response.greeting is not None:
            state.greeting = response.greeting
            logger.info("Generated greeting for {name}", name=state.name)
        else:
            logger.error("Could not generate greeting", error=response.error)
            state.greeting = f"Hello {state.name}!"

        return state


    async def __node_name_fact(self, state: State):
        if state.greeting is None:
            logger.warning("No greeting generated, using default")
            state.greeting = f"Hello {state.name}!"

        request = NameFactRequest(
            name=state.name,
        )

        input_dict = {"messages": [HumanMessage(content=request.model_dump_json())]}
        agent_response = await self.name_fact_agent.ainvoke(input_dict, config=RunnableConfig(recursion_limit=100))
        response: NameFactResponse = agent_response["structured_response"]

        if response.fact is not None:
            state.fact = response.fact
            logger.info("Generated fact about the name {name}", name=state.name)
        else:
            logger.error("Could not generate name fact", error=response.error)
            state.fact = "Your name is unique and special!"

        # Combine greeting and fact into final message
        state.message = f"{state.greeting}, here's a random fact about your name: {state.fact}"
        logger.info("Created final message for {name}", name=state.name)

        return state