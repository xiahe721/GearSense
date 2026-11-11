"""Tests for assistant configuration: encryption, precedence, and no read-back."""

from __future__ import annotations

import asyncio
import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.assistant import config as assistant_config
from app.db.models import AssistantSettings, User
from app.db.session import Base
from app.errors import DomainError

SECRET = "sk-live-8f2b-not-a-real-key"
SETTINGS = dict(
    assistant_model=None,
    assistant_api_key=None,
    assistant_base_url=None,
    environment="development",
    secret_key="test-secret",
    secrets_key=None,
)


def payload(**overrides):
    from app.schemas.api import AssistantConfigRequest

    values = dict(provider="openai-compatible", model="gpt-4o-mini", base_url=None, api_key=SECRET, label="team key")
    values.update(overrides)
    return AssistantConfigRequest(**values)


class AssistantTestBase(unittest.TestCase):
    def setUp(self) -> None:
        self.engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
        Base.metadata.create_all(self.engine)
        self.session_factory = sessionmaker(bind=self.engine)
        self.db = self.session_factory()
        self.db.add(User(id="admin-1", username="admin", password_hash="x", role="admin"))
        self.db.commit()
        self.patch = patch("app.assistant.config.settings", SimpleNamespace(**SETTINGS))
        self.patch.start()

    def tearDown(self) -> None:
        self.patch.stop()
        self.db.close()
        self.engine.dispose()

class AssistantConfigTests(AssistantTestBase):
    def test_key_is_encrypted_at_rest(self) -> None:
        assistant_config.save(self.db, payload(), "admin-1")
        row = self.db.get(AssistantSettings, "default")
        self.assertNotIn(SECRET, row.api_key_cipher)
        self.assertEqual(assistant_config.decrypt(row.api_key_cipher), SECRET)

    def test_saved_config_is_not_readable_back_from_describe(self) -> None:
        assistant_config.save(self.db, payload(), "admin-1")
        body = assistant_config.describe(self.db)
        self.assertTrue(body["api_key_set"])
        self.assertEqual(body["api_key_label"], "team key")
        self.assertEqual(body["model"], "gpt-4o-mini")
        self.assertNotIn(SECRET, json.dumps(body, default=str))
        self.assertNotIn('"api_key":', json.dumps(body, default=str))

    def test_omitting_the_key_keeps_the_existing_one(self) -> None:
        assistant_config.save(self.db, payload(), "admin-1")
        assistant_config.save(self.db, payload(api_key=None, model="gpt-4.1-mini"), "admin-1")
        body = assistant_config.describe(self.db)
        self.assertTrue(body["api_key_set"])
        self.assertEqual(body["model"], "gpt-4.1-mini")
        self.assertEqual(assistant_config.decrypt(self.db.get(AssistantSettings, "default").api_key_cipher), SECRET)

    def test_empty_key_clears_it(self) -> None:
        assistant_config.save(self.db, payload(), "admin-1")
        assistant_config.save(self.db, payload(api_key=""), "admin-1")
        self.assertFalse(assistant_config.describe(self.db)["api_key_set"])

    def test_database_wins_over_environment(self) -> None:
        assistant_config.save(self.db, payload(provider="mock", model="mock"), "admin-1")
        env = SimpleNamespace(**{**SETTINGS, "assistant_model": "openai:other-model"})
        with patch("app.assistant.config.settings", env):
            resolved = assistant_config.resolve(self.db)
        self.assertEqual(resolved.source, "database")
        self.assertEqual(resolved.model, "mock")

    def test_environment_is_a_development_fallback_only(self) -> None:
        env = SimpleNamespace(**{**SETTINGS, "assistant_model": "openai:gpt-4o-mini", "assistant_api_key": "sk-env"})
        with patch("app.assistant.config.settings", env):
            self.assertEqual(assistant_config.resolve(self.db).model, "gpt-4o-mini")
        production = SimpleNamespace(**{**SETTINGS, "environment": "production", "assistant_model": "openai:gpt-4o-mini"})
        with patch("app.assistant.config.settings", production):
            self.assertIsNone(assistant_config.resolve(self.db))

    def test_mock_provider_is_recognised(self) -> None:
        assistant_config.save(self.db, payload(provider="mock", model="mock"), "admin-1")
        self.assertTrue(assistant_config.resolve(self.db).is_mock)

    def test_base_url_is_restricted(self) -> None:
        with self.assertRaises(DomainError) as context:
            assistant_config.save(self.db, payload(base_url="file:///etc/passwd"), "admin-1")
        self.assertEqual(context.exception.code, "ASSISTANT_BASE_URL_INVALID")
        with self.assertRaises(DomainError) as blocked:
            assistant_config.save(self.db, payload(base_url="http://169.254.169.254/latest"), "admin-1")
        self.assertEqual(blocked.exception.code, "ASSISTANT_BASE_URL_BLOCKED")

    def test_allowed_host_is_accepted(self) -> None:
        assistant_config.save(self.db, payload(base_url="http://localhost:11434/v1"), "admin-1")
        self.assertEqual(assistant_config.describe(self.db)["base_url"], "http://localhost:11434/v1")

    def test_production_requires_a_secrets_key(self) -> None:
        with patch("app.assistant.config.settings", SimpleNamespace(**{**SETTINGS, "environment": "production"})):
            with self.assertRaises(DomainError) as context:
                assistant_config.save(self.db, payload(), "admin-1")
        self.assertEqual(context.exception.code, "SECRETS_KEY_MISSING")

    def test_describe_does_not_need_to_decrypt(self) -> None:
        assistant_config.save(self.db, payload(), "admin-1")
        broken = SimpleNamespace(**{**SETTINGS, "secrets_key": None, "environment": "production"})
        with patch("app.assistant.config.settings", broken):
            # The admin page must stay usable even when the key cannot be read.
            body = assistant_config.describe(self.db)
            self.assertTrue(body["api_key_set"])
            with self.assertRaises(DomainError):
                assistant_config.resolve(self.db)

    def test_sanitize_strips_the_key(self) -> None:
        message = assistant_config.sanitize(f"Incorrect API key provided: {SECRET}", SECRET)
        self.assertNotIn(SECRET, message)
        self.assertIn("***", message)


class AdminApiTests(AssistantTestBase):
    def setUp(self) -> None:
        super().setUp()
        from app.api.v1 import admin

        self.admin = admin

    def user(self, role: str = "admin"):
        return User(id="admin-1", username="admin", password_hash="x", role=role)

    def test_admin_reads_metadata_only(self) -> None:
        self.admin.write_assistant(payload(), self.user(), self.db)
        body = self.admin.read_assistant(self.user(), self.db)
        self.assertNotIn(SECRET, json.dumps(body, default=str))
        self.assertTrue(body["api_key_set"])

    def test_admin_can_clear_the_key(self) -> None:
        self.admin.write_assistant(payload(), self.user(), self.db)
        body = self.admin.clear_assistant_key(self.user(), self.db)
        self.assertFalse(body["api_key_set"])

    def test_verify_reports_missing_configuration(self) -> None:
        body = asyncio.run(self.admin.verify_assistant(self.user(), self.db))
        self.assertFalse(body["ok"])

    def test_verify_skips_mock_configuration(self) -> None:
        self.admin.write_assistant(payload(provider="mock", model="mock"), self.user(), self.db)
        body = asyncio.run(self.admin.verify_assistant(self.user(), self.db))
        self.assertTrue(body["ok"])

    def test_non_admin_is_rejected(self) -> None:
        from app.auth.dependencies import require_roles

        dependency = require_roles("admin")
        with self.assertRaises(DomainError) as context:
            dependency(self.user("researcher"))
        self.assertEqual(context.exception.status_code, 403)


if __name__ == "__main__":
    unittest.main()