"""Small stdlib-only password and signed bearer-token helpers."""
import base64, hashlib, hmac, json, os, re, secrets, time
_ITERATIONS = 310_000
_MIN_VERIFY_ITERATIONS = 100_000
_MAX_VERIFY_ITERATIONS = 1_000_000
_TOKEN_TTL = 604800
_USERNAME = re.compile(r"^[a-zA-Z0-9_.-]{3,30}$")

def valid_username(value: str) -> bool:
    return isinstance(value, str) and bool(_USERNAME.fullmatch(value))

def _b64encode(value: bytes) -> str:
    return base64.urlsafe_b64encode(value).decode("ascii").rstrip("=")

def _b64decode(value: str) -> bytes:
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", value):
        raise ValueError("Invalid base64url value.")
    return base64.urlsafe_b64decode(value + "=" * (-len(value) % 4))

def hash_password(password: str) -> str:
    if not isinstance(password, str) or not 10 <= len(password) <= 128:
        raise ValueError("Password must contain 10-128 characters.")
    salt = secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, _ITERATIONS)
    return "pbkdf2_sha256$" + str(_ITERATIONS) + "$" + _b64encode(salt) + "$" + _b64encode(digest)

def verify_password(password: str, encoded: str) -> bool:
    """Bound verification work so stored hash metadata cannot request unbounded CPU."""
    try:
        if not isinstance(password, str) or not isinstance(encoded, str): return False
        algorithm, iterations_text, salt_text, digest_text = encoded.split("$", 3)
        if algorithm != "pbkdf2_sha256" or not iterations_text.isdigit(): return False
        iterations = int(iterations_text)
        if not _MIN_VERIFY_ITERATIONS <= iterations <= _MAX_VERIFY_ITERATIONS: return False
        salt, expected = _b64decode(salt_text), _b64decode(digest_text)
        if len(salt) != 16 or len(expected) != hashlib.sha256().digest_size: return False
        actual = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, iterations)
        return hmac.compare_digest(actual, expected)
    except (ValueError, TypeError, AttributeError, UnicodeError): return False

def _secret() -> bytes:
    value = os.getenv("AUTH_SECRET", "")
    if len(value) < 32: raise RuntimeError("Set AUTH_SECRET to a random secret containing at least 32 characters.")
    return value.encode("utf-8")

def issue_token(user_id: str) -> str:
    if not isinstance(user_id, str) or not user_id or len(user_id) > 128:
        raise ValueError("A valid user ID is required.")
    now = int(time.time())
    header = _b64encode(json.dumps({"alg":"HS256","typ":"JWT"}, separators=(",", ":")).encode())
    payload = _b64encode(json.dumps({"sub":user_id,"iat":now,"exp":now + _TOKEN_TTL}, separators=(",", ":"), sort_keys=True).encode())
    body = header + "." + payload
    signature = _b64encode(hmac.new(_secret(), body.encode("ascii"), hashlib.sha256).digest())
    return body + "." + signature

def read_token(token: str) -> str:
    try:
        if not isinstance(token, str) or len(token) > 2048: raise ValueError("Invalid token.")
        header_text, payload_text, signature = token.split(".")
        body = header_text + "." + payload_text
        expected = _b64encode(hmac.new(_secret(), body.encode("ascii"), hashlib.sha256).digest())
        if not hmac.compare_digest(signature, expected): raise ValueError("Invalid signature.")
        header, claims = json.loads(_b64decode(header_text)), json.loads(_b64decode(payload_text))
        if not isinstance(header, dict) or header.get("alg") != "HS256" or header.get("typ") != "JWT":
            raise ValueError("Unsupported token header.")
        if not isinstance(claims, dict): raise ValueError("Invalid claims.")
        subject, issued, expires = claims.get("sub"), claims.get("iat"), claims.get("exp")
        now = int(time.time())
        if (not isinstance(subject, str) or not subject or len(subject) > 128
                or not isinstance(issued, int) or isinstance(issued, bool)
                or not isinstance(expires, int) or isinstance(expires, bool)
                or issued > now + 60 or expires <= now or expires <= issued
                or expires - issued > _TOKEN_TTL):
            raise ValueError("Invalid or expired token claims.")
        return subject
    except (ValueError, TypeError, KeyError, json.JSONDecodeError, UnicodeError) as exc:
        raise ValueError("Invalid or expired access token.") from exc
