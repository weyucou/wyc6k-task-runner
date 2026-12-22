# Copyright (c) 2026 MNKT
import os

AWS_DEFAULT_REGION: str = os.getenv("AWS_DEFAULT_REGION", "ap-northeast-1")
SECRETS_MANAGER_ENDPOINT_URL: str = os.getenv("SECRETS_MANAGER_ENDPOINT_URL", "")
ZAATAR_SEARCH_API_URL: str = os.getenv("ZAATAR_SEARCH_API_URL", "")

# How an LLM call is retried on a transient error (marvin/llm/retry.py).
LLM_MAX_RETRIES: int = int(os.getenv("LLM_MAX_RETRIES", "4"))
LLM_RETRY_BASE_DELAY_SECONDS: float = float(os.getenv("LLM_RETRY_BASE_DELAY_SECONDS", "2"))
LLM_RETRY_MAX_DELAY_SECONDS: float = float(os.getenv("LLM_RETRY_MAX_DELAY_SECONDS", "10"))
# The longest server-requested delay to wait for; a longer one fails the call.
LLM_RETRY_AFTER_MAX_SECONDS: float = float(os.getenv("LLM_RETRY_AFTER_MAX_SECONDS", "60"))
