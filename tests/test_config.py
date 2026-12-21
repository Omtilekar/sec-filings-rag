"""Tests for src.config: defaults, overrides, validation, caching, and the
no-directory-side-effect guarantee."""

import pytest

from src.config import ConfigError, get_settings, load_settings

_ENV_VARS = (
    "APP_ENV", "LOG_LEVEL", "DEVICE", "EMBEDDING_MODEL",
    "GENERATION_PROVIDER", "GENERATION_MODEL", "STORAGE_ROOT", "SEC_USER_AGENT",
    "INPUT_GUARD_MAX_LENGTH", "RETRIEVAL_CACHE_ENABLED",
    "RETRIEVAL_CACHE_MAX_ENTRIES", "RETRIEVAL_CACHE_TTL_SECONDS",
    "RETRIEVAL_CACHE_SCHEMA_VERSION",
)


def test_defaults_load_without_any_env_override(monkeypatch):
    for var in _ENV_VARS:
        monkeypatch.delenv(var, raising=False)
    # Isolate from whatever a real local .env file happens to contain (e.g.
    # a developer's own GENERATION_PROVIDER/GENERATION_MODEL/OPENROUTER_API_KEY
    # for Task 1.7's live smoke) - clearing os.environ above is not enough,
    # since load_settings() would otherwise repopulate these vars from .env.
    monkeypatch.setattr("src.config.load_dotenv", lambda *a, **k: None)
    get_settings.cache_clear()

    s = get_settings()
    assert s.app_env == "development"
    assert s.log_level == "INFO"
    assert s.device == "auto"
    assert s.embedding_model == "BAAI/bge-small-en-v1.5"
    assert s.generation_provider is None
    assert s.generation_model is None
    assert s.sec_user_agent is None
    assert s.input_guard_max_length == 2000
    assert s.retrieval_cache_enabled is True
    assert s.retrieval_cache_max_entries == 512
    assert s.retrieval_cache_ttl_seconds == 900
    assert s.retrieval_cache_schema_version == "v1"


def test_storage_root_default_is_repo_relative(monkeypatch):
    monkeypatch.delenv("STORAGE_ROOT", raising=False)
    get_settings.cache_clear()
    s = get_settings()
    # relationship, not a personal absolute path literal
    # (resolved, because data/ may be a link to another disk)
    assert s.storage_root == (s.repo_root / "data").resolve()


def test_repo_root_is_derived_not_hardcoded():
    s = get_settings()
    assert (s.repo_root / "src" / "config.py").is_file()


def test_env_overrides_are_respected(monkeypatch, tmp_path):
    monkeypatch.setenv("APP_ENV", "test")
    monkeypatch.setenv("LOG_LEVEL", "DEBUG")
    monkeypatch.setenv("DEVICE", "cpu")
    monkeypatch.setenv("EMBEDDING_MODEL", "test-model")
    monkeypatch.setenv("STORAGE_ROOT", str(tmp_path / "alt_data"))
    get_settings.cache_clear()

    s = get_settings()
    assert s.app_env == "test"
    assert s.log_level == "DEBUG"
    assert s.device == "cpu"
    assert s.embedding_model == "test-model"
    assert s.storage_root == (tmp_path / "alt_data").resolve()


@pytest.mark.parametrize(
    "var,bad_value",
    [
        ("APP_ENV", "banana"), ("LOG_LEVEL", "LOUD"), ("DEVICE", "tpu"),
        ("INPUT_GUARD_MAX_LENGTH", "not-a-number"),
        ("INPUT_GUARD_MAX_LENGTH", "0"),
        ("INPUT_GUARD_MAX_LENGTH", "-5"),
        ("RETRIEVAL_CACHE_ENABLED", "sometimes"),
        ("RETRIEVAL_CACHE_MAX_ENTRIES", "not-a-number"),
        ("RETRIEVAL_CACHE_MAX_ENTRIES", "0"),
        ("RETRIEVAL_CACHE_TTL_SECONDS", "-5"),
        ("RETRIEVAL_CACHE_SCHEMA_VERSION", ""),
    ],
)
def test_invalid_values_raise_config_error(monkeypatch, var, bad_value):
    monkeypatch.setenv(var, bad_value)
    get_settings.cache_clear()
    with pytest.raises(ConfigError):
        get_settings()


def test_input_guard_max_length_env_override(monkeypatch):
    monkeypatch.setenv("INPUT_GUARD_MAX_LENGTH", "500")
    get_settings.cache_clear()
    s = get_settings()
    assert s.input_guard_max_length == 500


def test_retrieval_cache_env_overrides(monkeypatch):
    monkeypatch.setenv("RETRIEVAL_CACHE_ENABLED", "false")
    monkeypatch.setenv("RETRIEVAL_CACHE_MAX_ENTRIES", "17")
    monkeypatch.setenv("RETRIEVAL_CACHE_TTL_SECONDS", "45")
    monkeypatch.setenv("RETRIEVAL_CACHE_SCHEMA_VERSION", "v2")
    get_settings.cache_clear()
    s = get_settings()
    assert s.retrieval_cache_enabled is False
    assert s.retrieval_cache_max_entries == 17
    assert s.retrieval_cache_ttl_seconds == 45
    assert s.retrieval_cache_schema_version == "v2"


def test_get_settings_is_cached_until_cleared(monkeypatch):
    monkeypatch.delenv("LOG_LEVEL", raising=False)
    get_settings.cache_clear()
    s1 = get_settings()
    assert s1.log_level == "INFO"

    monkeypatch.setenv("LOG_LEVEL", "DEBUG")
    s2 = get_settings()
    assert s2.log_level == "INFO", "cached value should not change until cache_clear()"

    get_settings.cache_clear()
    s3 = get_settings()
    assert s3.log_level == "DEBUG"


def test_no_directory_created_for_nonexistent_storage_root(monkeypatch, tmp_path):
    target = tmp_path / "does_not_exist_yet"
    monkeypatch.setenv("STORAGE_ROOT", str(target))
    get_settings.cache_clear()

    s = get_settings()
    assert s.storage_root == target.resolve()
    assert not target.exists()


def test_embedding_device_follows_device_unless_set(monkeypatch):
    monkeypatch.setattr("src.config.load_dotenv", lambda *a, **k: None)
    monkeypatch.setenv("DEVICE", "cuda")
    monkeypatch.delenv("EMBEDDING_DEVICE", raising=False)
    assert load_settings().embedding_device == "cuda"
    monkeypatch.setenv("EMBEDDING_DEVICE", "cpu")
    assert (load_settings().device, load_settings().embedding_device) == ("cuda", "cpu")
    monkeypatch.setenv("EMBEDDING_DEVICE", "gpu")
    with pytest.raises(ConfigError):
        load_settings()
