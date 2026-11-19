"""Login must not reveal which usernames exist.

The response body and status are already identical; what is left is time. An
unknown account now verifies against a throwaway hash, so both branches spend
the same PBKDF2 work, and every outcome carries a little random padding.
"""

from __future__ import annotations

import statistics
import time
import unittest
from unittest.mock import patch

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.api.v1.auth import login
from app.db.models import Base, User
from app.db.session import Base as SessionBase  # noqa: F401  (same metadata object)
from app.errors import DomainError
from app.schemas.api import LoginRequest
from app.security import DUMMY_PASSWORD_HASH, hash_password

PASSWORD = "change-me"
WRONG = "not-the-password"


class LoginTimingTests(unittest.TestCase):
    def setUp(self) -> None:
        self.engine = create_engine(
            "sqlite://",
            connect_args={"check_same_thread": False},
            poolclass=StaticPool,
        )
        Base.metadata.create_all(self.engine)
        self.session_factory = sessionmaker(bind=self.engine)
        with self.session_factory() as db:
            db.add(User(id="user-1", username="admin", password_hash=hash_password(PASSWORD), role="admin"))
            db.commit()

    def tearDown(self) -> None:
        self.engine.dispose()

    def attempt(self, username: str, password: str) -> float:
        started = time.perf_counter()
        with self.session_factory() as db:
            try:
                login(LoginRequest(username=username, password=password), db)
            except DomainError:
                pass
        return (time.perf_counter() - started) * 1000

    def test_unknown_account_does_the_same_work(self) -> None:
        with patch("app.api.v1.auth.burn_password_check") as burn:
            with self.session_factory() as db:
                with self.assertRaises(DomainError):
                    login(LoginRequest(username="ghost", password=WRONG), db)
        burn.assert_called_once_with(WRONG)

    def test_a_known_account_is_not_charged_the_dummy_check(self) -> None:
        with patch("app.api.v1.auth.burn_password_check") as burn:
            with self.session_factory() as db:
                with self.assertRaises(DomainError):
                    login(LoginRequest(username="admin", password=WRONG), db)
        burn.assert_not_called()

    def test_both_paths_take_the_same_time(self) -> None:
        samples = 8
        with patch("app.security.LOGIN_JITTER_SECONDS", 0.0):
            known = [self.attempt("admin", WRONG) for _ in range(samples)]
            unknown = [self.attempt("ghost", WRONG) for _ in range(samples)]
        known_median = statistics.median(known)
        unknown_median = statistics.median(unknown)
        # Before the fix this ratio was about 0.004; 0.25 leaves room for noise.
        self.assertLess(
            abs(unknown_median - known_median) / known_median,
            0.25,
            f"known={known_median:.2f}ms unknown={unknown_median:.2f}ms",
        )

    def test_the_dummy_hash_uses_the_same_parameters(self) -> None:
        self.assertTrue(DUMMY_PASSWORD_HASH.startswith("pbkdf2_sha256$310000$"))

    def test_failures_are_indistinguishable(self) -> None:
        bodies = []
        for username, password in (("admin", WRONG), ("ghost", WRONG)):
            with self.session_factory() as db:
                with self.assertRaises(DomainError) as context:
                    login(LoginRequest(username=username, password=password), db)
            bodies.append((context.exception.status_code, str(context.exception.detail), context.exception.code))
        self.assertEqual(bodies[0], bodies[1])
        self.assertEqual(bodies[0][0], 401)

    def test_a_disabled_account_cannot_log_in(self) -> None:
        with self.session_factory() as db:
            db.get(User, "user-1").is_active = False
            db.commit()
            with self.assertRaises(DomainError) as context:
                login(LoginRequest(username="admin", password=PASSWORD), db)
        self.assertEqual(context.exception.status_code, 401)
        self.assertEqual(str(context.exception.detail), "用户名或密码错误")

    def test_a_correct_login_still_succeeds(self) -> None:
        with self.session_factory() as db:
            result = login(LoginRequest(username="admin", password=PASSWORD), db)
        self.assertTrue(result.access_token)
        self.assertEqual(result.user.username, "admin")


if __name__ == "__main__":
    unittest.main()