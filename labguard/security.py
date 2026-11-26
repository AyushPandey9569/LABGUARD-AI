"""Local user accounts, roles and permissions.

Passwords are stored only as PBKDF2-HMAC-SHA256 hashes with a random 16-byte salt and 200,000
iterations (Python standard library, no extra dependency). Roles:

    viewer    - see everything: live views, incidents, analytics, reports
    operator  - viewer + start/stop cameras, switch session modes, review incidents
    admin     - operator + settings, zones, notifications, user accounts and the audit log
"""

from __future__ import annotations

import hashlib
import hmac
import re
import secrets
import time

from labguard.storage.db import EventStore

ROLES = ("viewer", "operator", "admin")
PERMISSIONS = {
    "view": {"viewer", "operator", "admin"},
    "operate": {"operator", "admin"},      # cameras, session modes
    "review": {"operator", "admin"},       # incident review and verdicts
    "configure": {"admin"},                # settings, zones, notifications
    "manage_users": {"admin"},
}
ITERATIONS = 200_000
MIN_PASSWORD = 8
_USERNAME = re.compile(r"^[a-z0-9_.-]{3,32}$")


def hash_password(password: str, iterations: int = ITERATIONS) -> str:
    salt = secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, iterations)
    return f"pbkdf2_sha256${iterations}${salt.hex()}${digest.hex()}"


def verify_password(password: str, stored: str) -> bool:
    try:
        algo, iters, salt_hex, digest_hex = stored.split("$")
        if algo != "pbkdf2_sha256":
            return False
        digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), bytes.fromhex(salt_hex), int(iters))
        return hmac.compare_digest(digest.hex(), digest_hex)
    except (ValueError, TypeError):
        return False


def can(role: str | None, permission: str) -> bool:
    return role in PERMISSIONS.get(permission, set())


def validate_new_user(username: str, password: str, role: str) -> str | None:
    """Problem with the input, or None if it is acceptable."""
    if not _USERNAME.match(username or ""):
        return "Username: 3-32 characters, lowercase letters, digits, dot, dash or underscore."
    if role not in ROLES:
        return f"Role must be one of {', '.join(ROLES)}."
    if len(password or "") < MIN_PASSWORD:
        return f"Password must be at least {MIN_PASSWORD} characters."
    if password.lower() == password or not any(ch.isdigit() for ch in password):
        return "Password needs at least one capital letter and one digit."
    return None


class Accounts:
    def __init__(self, store: EventStore) -> None:
        self.store = store

    def any_users(self) -> bool:
        return bool(self.store.users())

    def create(self, username: str, password: str, role: str, display_name: str = "",
               actor: str | None = None) -> str | None:
        username = (username or "").strip().lower()
        problem = validate_new_user(username, password, role)
        if problem:
            return problem
        if self.store.get_user(username):
            return "That username already exists."
        self.store.add_user(username, display_name or username, role, hash_password(password))
        self.store.audit(actor or username, "user_created", f"{username} as {role}")
        return None

    def authenticate(self, username: str, password: str) -> dict | None:
        user = self.store.get_user((username or "").strip().lower())
        if not user or not user.get("active") or not verify_password(password or "", user["password_hash"]):
            self.store.audit((username or "").strip().lower() or None, "login_failed", "")
            return None
        self.store.update_user(user["username"], last_login_ts=time.time())
        self.store.audit(user["username"], "login", user["role"])
        return user

    def set_password(self, username: str, password: str, actor: str) -> str | None:
        problem = validate_new_user(username, password, "viewer")
        if problem and "Password" in problem:
            return problem
        self.store.update_user(username, password_hash=hash_password(password))
        self.store.audit(actor, "password_changed", username)
        return None

    def set_role(self, username: str, role: str, actor: str) -> str | None:
        if role not in ROLES:
            return "Unknown role."
        if role != "admin" and self._is_last_admin(username):
            return "Cannot remove the last admin."
        self.store.update_user(username, role=role)
        self.store.audit(actor, "role_changed", f"{username} -> {role}")
        return None

    def set_active(self, username: str, active: bool, actor: str) -> str | None:
        if not active and self._is_last_admin(username):
            return "Cannot disable the last admin."
        self.store.update_user(username, active=int(active))
        self.store.audit(actor, "user_enabled" if active else "user_disabled", username)
        return None

    def _is_last_admin(self, username: str) -> bool:
        admins = [u for u in self.store.users() if u["role"] == "admin" and u["active"]]
        return len(admins) == 1 and admins[0]["username"] == username
