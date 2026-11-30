import os

EMBEDDING_MODEL = "gemini-embedding-2-preview"
LLM_MODEL = "openai/gpt-oss-120b"
RETRIEVAL_K = 4
CHUNK_SIZE = 900
CHUNK_OVERLAP = 150
UPPER_TH = 0.7
LOWER_TH = 0.3
TAVILY_MAX_RESULTS = 5


def validate_environment() -> None:
    required = ["GROQ_API_KEY", "GOOGLE_API_KEY", "TAVILY_API_KEY"]
    missing = [key for key in required if not os.getenv(key)]
    if missing:
        raise EnvironmentError(
            "Missing environment variables: " + ", ".join(missing)
        )
