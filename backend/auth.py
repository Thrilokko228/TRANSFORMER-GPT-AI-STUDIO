"""Small stdlib-only password and bearer-token helpers for the learning studio."""
import base64, hashlib, hmac, json, os, re, secrets, time
_ITERATIONS = 310_000
_TOKEN_TTL = 604800
_USERNAME = re.compile(r"^[a-zA-Z0-9_.-]{3,30}$")
def valid_username(value: str) -> bool:
    return bool(_USERNAME.fullmatch(value or ""))
def hash_password(password: str) -> str:
    if not isinstance(password, str) or not 10 <= len(password) <= 128:
        raise ValueError("Password must contain 10-128 characters.")
    salt = secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode(), salt, _ITERATIONS)
    enc = lambda b: base64.urlsafe_b64encode(b).decode().rstrip("=")
    return "pbkdf2_sha256$%d$%s$%s" % (_ITERATIONS, enc(salt), enc(digest))
def verify_password(password: str, encoded: str) -> bool:
    try:
        algorithm, iterations, salt_text, digest_text = encoded.split("$", 3)
        if algorithm != "pbkdf2_sha256": return False
        dec = lambda s: base64.urlsafe_b64decode(s + "=" * (-len(s) % 4))
        actual = hashlib.pbkdf2_hmac("sha256", password.encode(), dec(salt_text), int(iterations))
        return hmac.compare_digest(actual, dec(digest_text))
    except (ValueError, TypeError, AttributeError): return False
def _secret() -> bytes:
    value = os.getenv("AUTH_SECRET", "")
    if len(value) < 32:
        raise RuntimeError("Set AUTH_SECRET to a random secret containing at least 32 characters.")
    return value.encode()
def issue_token(user_id: str) -> str:
    now = int(time.time())
    enc = lambda value: base64.urlsafe_b64encode(json.dumps(value, separators=(",", ":"), sort_keys=True).encode()).decode().rstrip("=")
    body = enc({"alg":"HS256","typ":"JWT"}) + "." + enc({"sub":user_id,"iat":now,"exp":now+_TOKEN_TTL})
    signature = base64.urlsafe_b64encode(hmac.new(_secret(), body.encode(), hashlib.sha256).digest()).decode().rstrip("=")
    return body + "." + signature
def read_token(token: str) -> str:
    try:
        header, payload, signature = token.split(".")
        body = header + "." + payload
        expected = base64.urlsafe_b64encode(hmac.new(_secret(), body.encode(), hashlib.sha256).digest()).decode().rstrip("=")
        if not hmac.compare_digest(signature, expected): raise ValueError("Invalid token signature.")
        dec = lambda s: json.loads(base64.urlsafe_b64decode(s + "=" * (-len(s) % 4)))
        claims = dec(payload)
        if claims.get("exp", 0) <= int(time.time()) or not claims.get("sub"): raise ValueError("Expired token.")
        return str(claims["sub"])
    except (ValueError, TypeError, KeyError, json.JSONDecodeError) as exc:
        raise ValueError("Invalid or expired access token.") from exc
