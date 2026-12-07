import asyncio
from dotenv import load_dotenv
from claude_agent_sdk import query, ClaudeAgentOptions

load_dotenv()  # .env se ANTHROPIC_API_KEY load karta hai


async def main():
    print("Starting...")

    options = ClaudeAgentOptions(
        model="claude-haiku-5-5",
        system_prompt="You are a friendly assistant. Answer in one sentence.",
        max_turns=1,
    )

    async for message in query(prompt="What is a multi-agent system?", options=options):
        name = type(message).__name__
        if name == "SystemMessage":
            print("SystemMessage -> (setup info, skipped)")
        else:
            print(name, "->", message)
        print("-" * 40)

    print("Done.")


asyncio.run(main())