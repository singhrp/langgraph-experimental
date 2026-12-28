from pathlib import Path
import boto3
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_aws import ChatBedrockConverse

bedrock_runtime_client = boto3.client(
    service_name="bedrock-runtime",
    region_name="us-east-1"
)

# us.anthropic.claude-fable-5-1
model_id = "us.anthropic.claude-sonnet-5"

llm = ChatBedrockConverse(
    model=model_id,
    client=bedrock_runtime_client,
    max_tokens=4096,
)

SKILLS_DIR = Path("./skills").resolve()


def get_available_skills() -> list[str]:
    """Return folder names that contain a SKILL.md file."""
    if not SKILLS_DIR.exists():
        return []
    return sorted(
        p.parent.name for p in SKILLS_DIR.glob("*/SKILL.md") if p.is_file()
    )


@tool
def use_skill(skill_name: str) -> str:
    """Load specialized instructions from a SKILL.md file for a specific domain.
    
    Args:
        skill_name: The exact name of the skill to load.
    """
    skill_path = SKILLS_DIR / skill_name / "SKILL.md"
    if not skill_path.is_file():
        available = ", ".join(get_available_skills())
        return f"Skill '{skill_name}' not found. Available skills: {available}"
    
    return skill_path.read_text(encoding="utf-8")

available = ", ".join(get_available_skills())
print(available)
base_prompt = (
    "You are a helpful technical assistant. "
    f"You have access to the following specialized skills: [{available}]. "
    "Before answering a specialized request, call `load_skill` with the "
    "matching skill name to retrieve the exact guidelines and workflow."
)


agent = create_agent(
    model=llm,
    tools=[use_skill],
    system_prompt=base_prompt,
)

if __name__ == "__main__":
    response = agent.invoke({
        "messages": [
            {
                "role": "user",
                "content": "Select * from order."
            }
        ]
    })
    print(response["messages"][-1].content)
