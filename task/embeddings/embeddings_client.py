import json
import requests

DIAL_EMBEDDINGS = "https://ai-proxy.lab.epam.com/openai/deployments/{model}/embeddings"


# Implement DialEmbeddingsClient:
# - constructor should apply deployment name and api key
# - create method `get_embeddings` that will generate embeddings for input list
#   (don't forget about dimensions) with Embedding model and return back a dict
#   with indexed embeddings (key is index from input list and value vector list)
class DialEmbeddingsClient:
    _endpoint: str
    _api_key: str

    def __init__(self, deployment_name: str, api_key: str):
        if not api_key or api_key.strip() == "":
            raise ValueError("API key cannot be null or empty")

        self._endpoint = DIAL_EMBEDDINGS.format(model=deployment_name)
        self._api_key = api_key

    def get_embeddings(
        self,
        inputs: list[str],
        dimensions: int | None = None,
        print_request: bool = False,
        **kwargs,
    ) -> dict[int, list[float]]:
        """
        Call DIAL embeddings endpoint and return dict:
        { index_in_input_list: embedding_vector_list }
        """
        if not inputs:
            return {}

        headers = {
            "api-key": self._api_key,
            "Content-Type": "application/json",
        }

        payload: dict = {
            "input": inputs,
            **kwargs,
        }
        if dimensions is not None:
            payload["dimensions"] = dimensions

        if print_request:
            print("📨 Embeddings request:")
            print(json.dumps(payload, indent=2)[:2000])

        response = requests.post(
            url=self._endpoint,
            headers=headers,
            json=payload,
            timeout=60,
        )

        if response.status_code != 200:
            raise Exception(
                f"HTTP {response.status_code} while getting embeddings: {response.text}"
            )

        data = response.json()
        result: dict[int, list[float]] = {}

        for item in data.get("data", []):
            idx = item.get("index")
            embedding = item.get("embedding")
            if idx is not None and embedding is not None:
                result[int(idx)] = embedding

        if not result:
            raise ValueError("No embeddings returned from DIAL API")

        return result
