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
        with self.assertRaises(ValueError): hash_password("short")
    def test_username_validation(self):
        self.assertTrue(valid_username("learner_01"))
        self.assertFalse(valid_username("x"))
        self.assertFalse(valid_username("bad username"))
    def test_signed_token_round_trip_and_tamper_detection(self):
        with patch.dict(os.environ, {"AUTH_SECRET":"test-secret-" * 4}):
            token = issue_token("user-123")
            self.assertEqual(read_token(token), "user-123")
            parts = token.split(".")\n            signature = parts[2]\n            parts[2] = ("A" if signature[0] != "A" else "B") + signature[1:]\n            tampered = ".".join(parts)
            with self.assertRaises(ValueError): read_token(tampered)
    def test_token_requires_configured_secret(self):
        with patch.dict(os.environ, {"AUTH_SECRET":""}):
            with self.assertRaises(RuntimeError): issue_token("user-123")

if __name__ == "__main__": unittest.main()
