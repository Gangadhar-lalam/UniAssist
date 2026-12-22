
import os
from dotenv import load_dotenv

from pydantic import BaseModel
from langchain_groq import ChatGroq
from deepeval.models import DeepEvalBaseLLM


load_dotenv()


class GroqJudge(DeepEvalBaseLLM):

    def __init__(self):
        self.model = ChatGroq(
            model=os.getenv("GROQ_MODEL"),
            api_key=os.getenv("GROQ_API_KEY"),
            temperature=0
        )

    def load_model(self):
        return self.model

    def get_model_name(self):
        return "Groq Judge"

    
    def generate(
        self,
        prompt: str,
        schema: BaseModel | None = None
    ):
        if schema is None:
            return self.model.invoke(prompt).content

        structured_model = self.model.with_structured_output(
            schema,
            method="json_schema",
            strict=False
        )

        return structured_model.invoke(prompt)


    async def a_generate(
        self,
        prompt: str,
        schema: BaseModel | None = None
    ):
        if schema is None:
            response = await self.model.ainvoke(prompt)
            return response.content

        structured_model = self.model.with_structured_output(
            schema,
            method="json_schema",
            strict=False
        )

        return await structured_model.ainvoke(prompt)
