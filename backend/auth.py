"""Accounts and sessions, kept in a cache.

Uses Redis when REDIS_URL is set. Otherwise uses process memory,
which is cleared on restart (fine for local development only).
"""
import hashlib
import hmac
import os
import secrets
import threading
import time

from fastapi import Header, HTTPException

SESSION_TTL = 60 * 60 * 8  # 8 hours
ITERATIONS = 600_000
MAX_ATTEMPTS = 5
LOCK_SECONDS = 60 * 15


class MemoryCache:
    def __init__(self):
        self.data = {}
        self.lock = threading.Lock()

    def _get(self, key):
        value, expires = self.data.get(key, (None, None))
        if expires and expires < time.time():
            del self.data[key]
            return None
        return value

    def get(self, key):
        with self.lock:
            return self._get(key)

    def set(self, key, value, ex=None, nx=False):
        with self.lock:
            if nx and self._get(key) is not None:
                return None
            self.data[key] = (value, time.time() + ex if ex else None)
            return True

    def incr(self, key):
        with self.lock:
            value = int(self._get(key) or 0) + 1
            expires = self.data[key][1] if key in self.data else None
            self.data[key] = (value, expires)
            return value

    def expire(self, key, seconds):
        with self.lock:
            if self._get(key) is not None:
                self.data[key] = (self.data[key][0], time.time() + seconds)

    def delete(self, key):
        with self.lock:
            self.data.pop(key, None)


if os.getenv("REDIS_URL"):
    import redis
    cache = redis.Redis.from_url(os.environ["REDIS_URL"], decode_responses=True)
else:
    cache = MemoryCache()


def _hash(password, salt):
    return hashlib.pbkdf2_hmac(
        "sha256", password.encode(), bytes.fromhex(salt), ITERATIONS
    ).hex()


def _start_session(username, salt):
    token = secrets.token_urlsafe(32)
    # The salt changes on password reset, which ends older sessions.
    cache.set(f"session:{token}", f"{username}:{salt}", ex=SESSION_TTL)
    return {"success": True, "username": username, "token": token}


def _new_record(password):
    if not 8 <= len(password) <= 128:
        raise HTTPException(400, "Password must be 8-128 characters.")
    salt = secrets.token_hex(16)
    code = secrets.token_hex(8)
    code_hash = hashlib.sha256(code.encode()).hexdigest()
    return f"{salt}:{_hash(password, salt)}:{code_hash}", salt, code


def _count_attempt(username, client):
    key = f"attempts:{username}:{client}"
    count = cache.incr(key)
    if count == 1:
        cache.expire(key, LOCK_SECONDS)
    if count > MAX_ATTEMPTS:
        raise HTTPException(429, "Too many attempts. Try again in 15 minutes.")
    return key


def register_user(username, password):
    username = username.strip().lower()
    if not 3 <= len(username) <= 32 or not username.replace("_", "").isalnum():
        raise HTTPException(400, "Username must be 3-32 letters, numbers or underscores.")
    record, salt, code = _new_record(password)
    if not cache.set(f"user:{username}", record, nx=True):
        raise HTTPException(409, "Username is already taken.")
    return {**_start_session(username, salt), "recovery_code": code}


def login_user(username, password, client):
    username = username.strip().lower()
    key = _count_attempt(username, client)
    record = cache.get(f"user:{username}")
    if record:
        salt, expected, _ = record.split(":")
        if hmac.compare_digest(_hash(password, salt), expected):
            cache.delete(key)
            return _start_session(username, salt)
    raise HTTPException(401, "Invalid username or password.")


def reset_password(username, recovery_code, password, client):
    username = username.strip().lower()
    key = _count_attempt(username, client)
    record = cache.get(f"user:{username}")
    given = hashlib.sha256(recovery_code.strip().lower().encode()).hexdigest()
    if not record or not hmac.compare_digest(given, record.split(":")[2]):
        raise HTTPException(401, "Invalid username or recovery code.")
    new_record, salt, code = _new_record(password)
    cache.set(f"user:{username}", new_record)
    cache.delete(key)
    return {**_start_session(username, salt), "recovery_code": code}


def _token(authorization):
    return (authorization or "").removeprefix("Bearer ")


def require_user(authorization: str | None = Header(None)):
    session = cache.get(f"session:{_token(authorization)}")
    if session:
        username, salt = session.split(":")
        record = cache.get(f"user:{username}")
        if record and record.startswith(f"{salt}:"):
            return username
    raise HTTPException(401, "Session expired. Please sign in again.")


def end_session(authorization):
    cache.delete(f"session:{_token(authorization)}")
