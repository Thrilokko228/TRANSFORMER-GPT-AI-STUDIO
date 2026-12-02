import os
import unittest
from unittest.mock import patch
from backend.auth import hash_password, verify_password, valid_username, issue_token, read_token


class AuthenticationHelpersTests(unittest.TestCase):
    def test_password_hash_is_salted_and_verifiable(self):
        first = hash_password("correct horse battery staple")
        second = hash_password("correct horse battery staple")
        self.assertNotEqual(first, second)
        self.assertTrue(verify_password("correct horse battery staple", first))
        self.assertFalse(verify_password("wrong password", first))

    def test_password_length_is_enforced(self):
        with self.assertRaises(ValueError):
            hash_password("short")

    def test_username_validation(self):
        self.assertTrue(valid_username("learner_01"))
        self.assertFalse(valid_username("x"))
        self.assertFalse(valid_username("bad username"))
        self.assertFalse(valid_username(None))

    def test_password_verification_rejects_unbounded_iteration_metadata(self):
        self.assertFalse(verify_password("password", "pbkdf2_sha256$999999999$YWJj$YWJj"))
        self.assertFalse(verify_password("password", "pbkdf2_sha256$1$YWJj$YWJj"))
        self.assertFalse(verify_password("password", "unknown$310000$YWJj$YWJj"))

    def test_signed_token_round_trip_and_tamper_detection(self):
        with patch.dict(os.environ, {"AUTH_SECRET": "test-secret-" * 4}):
            token = issue_token("user-123")
            self.assertEqual(read_token(token), "user-123")
            parts = token.split(".")
            signature = parts[2]
            parts[2] = ("A" if signature[0] != "A" else "B") + signature[1:]
            with self.assertRaises(ValueError):
                read_token(".".join(parts))

    def test_token_requires_configured_secret(self):
        with patch.dict(os.environ, {"AUTH_SECRET": ""}):
            with self.assertRaises(RuntimeError):
                issue_token("user-123")

    def test_token_rejects_wrong_algorithm_even_with_valid_signature(self):
        import base64
        import hashlib
        import hmac
        import json
        with patch.dict(os.environ, {"AUTH_SECRET": "test-secret-" * 4}):
            token = issue_token("user-123")
            _, payload, _ = token.split(".")
            header = base64.urlsafe_b64encode(json.dumps(
                {"alg": "none", "typ": "JWT"}, separators=(",", ":")
            ).encode()).decode().rstrip("=")
            body = header + "." + payload
            signature = base64.urlsafe_b64encode(hmac.new(
                os.environ["AUTH_SECRET"].encode(), body.encode("ascii"), hashlib.sha256
            ).digest()).decode().rstrip("=")
            with self.assertRaises(ValueError):
                read_token(body + "." + signature)

    def test_token_rejects_oversized_input(self):
        with patch.dict(os.environ, {"AUTH_SECRET": "test-secret-" * 4}):
            with self.assertRaises(ValueError):
                read_token("x" * 2049)


if __name__ == "__main__":
    unittest.main()
