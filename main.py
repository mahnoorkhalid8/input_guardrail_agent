import os
import asyncio
from agents import Agent, Runner, AsyncOpenAI, OpenAIChatCompletionsModel, InputGuardrailTripwireTriggered, input_guardrail, GuardrailFunctionOutput
from agents.run import RunConfig
import rich
from dotenv import load_dotenv
from pydantic import BaseModel

load_dotenv()

openai_api_key = os.getenv("OPENAI_API_KEY")
gemini_api_key = os.getenv("GEMINI_API_KEY")
if not gemini_api_key:
    raise ValueError("GEMINI_API_KEY is not present in .env file.")
    
external_client = AsyncOpenAI(
    api_key=gemini_api_key,
    base_url="https://generativelanguage.googleapis.com/v1beta/openai"
)

model = OpenAIChatCompletionsModel(
    model="gemini-2.0-flash",
    openai_client=external_client,
)

config = RunConfig(
    model_provider=external_client,
    model=model
)

class ClassChangeCheck(BaseModel):
    reasoning: str
    isChange: bool
    
checker_agent = Agent(
    name="CheckerAgent",
    instructions="""
    You check if the student is asking to change, shift, or move their class timings.
    If yes, set isChange=True, else False.""",
    model=model,
    output_type=ClassChangeCheck
)

@input_guardrail
async def check_class_change(ctx, agent: Agent, input: str):
    result = await Runner.run(
        starting_agent=checker_agent,
        input=input,
        run_config=config,
        context=ctx
    )
    rich.print("[bold yellow]Guardrail Check Output:[/bold yellow]", result.final_output)
    
    return GuardrailFunctionOutput(
        output_info=result.final_output,
        tripwire_triggered=result.final_output.isChange
    )

teacher_agent = Agent(
    name="TeacherAgent",
    instructions="You are a teacher agent, who answers student's questions.",
    model=model
)

policy_agent = Agent(
    name="PolicyAgent",
    instructions="You enforce school policies and ensure class rules are followed.",
    model=model,
    input_guardrails=[check_class_change],
    handoffs=[teacher_agent]
)

async def main():
    try:
        result = await Runner.run(
            starting_agent=policy_agent,
            input="I want to change my class timings 😭😭",
            run_config=config
        )
        rich.print("[bold green]Final Output:[/bold green]", result.final_output)
        
    except InputGuardrailTripwireTriggered:
        rich.print("[bold red] Input Guardrail Triggered:[/bold red]")
        
if __name__ == "__main__":
    asyncio.run(main())