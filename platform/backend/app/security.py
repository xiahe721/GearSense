from __future__ import annotations

import base64
import hashlib
import hmac
import random
import secrets
import time


def hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode(), salt, 310_000)
    return "pbkdf2_sha256$310000$%s$%s" % (base64.urlsafe_b64encode(salt).decode(), base64.urlsafe_b64encode(digest).decode())


#: Hash of a random value, verified when the account does not exist. The login
#: path must spend the same work either way, or the response time tells an
#: attacker which usernames are real.
DUMMY_PASSWORD_HASH = hash_password(secrets.token_urlsafe(32))


def burn_password_check(password: str) -> None:
    """Spend the same PBKDF2 work as a real verification, discarding the result."""
    verify_password(password, DUMMY_PASSWORD_HASH)


#: Upper bound of the random padding added to every login response. It hides
#: the small residual differences (row lookup, token signing) behind noise; it
#: is not a substitute for equal work or for rate limiting.
LOGIN_JITTER_SECONDS = 0.008


def pad_response_time() -> None:
    time.sleep(random.uniform(0, LOGIN_JITTER_SECONDS))


def verify_password(password: str, encoded: str) -> bool:
    try:
        algorithm, rounds, salt, digest = encoded.split("$", 3)
        if algorithm != "pbkdf2_sha256": return False
        actual = hashlib.pbkdf2_hmac("sha256", password.encode(), base64.urlsafe_b64decode(salt), int(rounds))
        return hmac.compare_digest(actual, base64.urlsafe_b64decode(digest))
    except (ValueError, TypeError):
        return False


def issue_token(user_id: str, secret: str, ttl: int = 86_400) -> str:
    payload = f"{user_id}:{int(time.time()) + ttl}"
    signature = hmac.new(secret.encode(), payload.encode(), hashlib.sha256).hexdigest()
    return base64.urlsafe_b64encode(f"{payload}:{signature}".encode()).decode()


def read_token(token: str, secret: str) -> str | None:
    try:
        user_id, expiry, signature = base64.urlsafe_b64decode(token).decode().rsplit(":", 2)
        payload = f"{user_id}:{expiry}"
        expected = hmac.new(secret.encode(), payload.encode(), hashlib.sha256).hexdigest()
        return user_id if int(expiry) >= int(time.time()) and hmac.compare_digest(signature, expected) else None
    except (ValueError, TypeError, UnicodeError):
        return None
