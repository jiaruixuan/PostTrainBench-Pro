"""Harbor agent using PostTrainBench-Pro's native foreground Codex launcher."""
from harbor.agents.base import BaseAgent


class PostTrainCodex(BaseAgent):
    @staticmethod
    def name() -> str:
        return "posttrain-codex"

    def version(self) -> str:
        return "1.0.0"

    async def setup(self, environment):
        pass

    async def run(self, instruction, environment, context):
        await environment.run_codex(instruction, self.model_name or "gpt-5.6-sol")
