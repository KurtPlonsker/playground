from langchain_ollama import ChatOllama
import asyncio

from Greeting_Agent import GreetingGraphBuilder


async def main():
    llm = ChatOllama(model="qwen2.5:7b", temperature=0)
    graph = GreetingGraphBuilder(llm).compile()
    while True:
        name = input("Enter a name: ").strip()
        if not name:
            continue
        result = await graph.ainvoke({"name": name})
        print(result)
        break


if __name__ == "__main__":
    asyncio.run(main())