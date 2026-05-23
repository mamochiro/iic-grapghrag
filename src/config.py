from __future__ import annotations

import os
from functools import lru_cache  # makes get_config() a singleton — .env is read once per process

from pydantic import Field  # type validation on every config field; bad env values raise at startup, not mid-request
from pydantic_settings import BaseSettings, SettingsConfigDict  # reads .env automatically — no manual os.getenv() calls needed


class Config(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")

    # Neo4j
    neo4j_uri: str = Field("bolt://localhost:7688", alias="NEO4J_URI")
    neo4j_username: str = Field("neo4j", alias="NEO4J_USERNAME")
    neo4j_password: str = Field("password", alias="NEO4J_PASSWORD")

    # SSL (macOS fix for aiohttp)
    ssl_cert_file: str = Field("", alias="SSL_CERT_FILE")

    # NVIDIA NIM (embeddings only)
    nvidia_api_key: str = Field("", alias="NVIDIA_API_KEY")
    nvidia_embedding_model: str = Field("nvidia/nv-embedqa-e5-v5", alias="NVIDIA_EMBEDDING_MODEL")

    # Groq (chat: routing, extraction, synthesis — free tier)
    groq_api_key: str = Field("", alias="GROQ_API_KEY")
    groq_chat_model: str = Field("llama-3.3-70b-versatile", alias="GROQ_CHAT_MODEL")

    # Data ingestion — comma-separated URLs to fetch and index
    data_urls: str = Field("", alias="DATA_URLS")

    # Confluence
    confluence_url: str = Field("", alias="CONFLUENCE_URL")
    confluence_username: str = Field("", alias="CONFLUENCE_USERNAME")
    confluence_api_token: str = Field("", alias="CONFLUENCE_API_TOKEN")
    confluence_spaces: str = Field("", alias="CONFLUENCE_SPACES")

    # GitLab
    gitlab_url: str = Field("https://gitlab.com", alias="GITLAB_URL")
    gitlab_token: str = Field("", alias="GITLAB_TOKEN")
    gitlab_projects: str = Field("", alias="GITLAB_PROJECTS")
    # Comma-separated path prefixes to fetch from GitLab repos (empty = README + wiki only)
    gitlab_code_paths: str = Field("", alias="GITLAB_CODE_PATHS")
    # Comma-separated file extensions to include when fetching code
    gitlab_code_extensions: str = Field(".ts,.tsx,.prisma", alias="GITLAB_CODE_EXTENSIONS")

    # UI
    ui_password: str = Field("", alias="UI_PASSWORD")

    # Obsidian vault
    obsidian_vault_path: str = Field("", alias="OBSIDIAN_VAULT_PATH")

    # agentmemory sidecar
    agentmemory_url: str = Field("http://localhost:3111", alias="AGENTMEMORY_URL")
    agentmemory_secret: str = Field("changeme", alias="AGENTMEMORY_SECRET")

    # LangSmith (optional)
    langchain_tracing_v2: bool = Field(False, alias="LANGCHAIN_TRACING_V2")
    langchain_api_key: str = Field("", alias="LANGCHAIN_API_KEY")
    langchain_project: str = Field("iic-graphrag", alias="LANGCHAIN_PROJECT")


@lru_cache(maxsize=1)
def get_config() -> Config:
    cfg = Config()
    if cfg.ssl_cert_file:
        os.environ.setdefault("SSL_CERT_FILE", cfg.ssl_cert_file)
    _warn_default_secrets(cfg)
    return cfg


def _warn_default_secrets(cfg: Config) -> None:
    import logging as _logging
    _log = _logging.getLogger(__name__)
    if cfg.neo4j_password == "password":
        _log.warning("NEO4J_PASSWORD is the default 'password' — set it in .env before going to production")
    if cfg.agentmemory_secret == "changeme":
        _log.warning("AGENTMEMORY_SECRET is the default 'changeme' — set it in .env before going to production")
