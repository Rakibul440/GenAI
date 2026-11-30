import os
import requests

from dotenv import load_dotenv
from langchain_core.embeddings import Embeddings

load_dotenv()


class OpenRouterEmbeddings(Embeddings):

    def __init__(
        self,
        model="openai/text-embedding-3-small"
    ):
        self.model = model

        self.api_key = os.getenv("OPENROUTER_API_KEY")

        self.url = "https://openrouter.ai/api/v1/embeddings"

        self.headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }

    def embed_documents(self, texts: list[str]) -> list[list[float]]:

        payload = {
            "model": self.model,
            "input": texts
        }

        response = requests.post(
            self.url,
            headers=self.headers,
            json=payload,
            timeout=60
        )

        response.raise_for_status()

        data = response.json()["data"]

        data.sort(key=lambda item: item["index"])

        return [
            item["embedding"]
            for item in data
        ]

    def embed_query(self, text: str) -> list[float]:

        return self.embed_documents([text])[0]