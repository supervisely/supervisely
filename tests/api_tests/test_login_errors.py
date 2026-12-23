import json
import unittest
from unittest.mock import patch

import requests

from supervisely.api.api import UserSession


def _response(status: int, body: str, reason: str = "") -> requests.Response:
    response = requests.Response()
    response.status_code = status
    response.reason = reason
    response._content = body.encode()
    return response


class TestLoginErrors(unittest.TestCase):
    def _error(self, response: requests.Response) -> str:
        with patch.object(UserSession, "_normalize_and_validate_server_url", return_value=True):
            session = UserSession("https://example.com")
        with patch.object(requests, "post", return_value=response):
            with self.assertRaises(RuntimeError) as context:
                session.log_in("login", "password")
        return str(context.exception)

    def test_server_message_is_shown(self):
        body = json.dumps({"error": "CAPTCHA_REQUIRED", "details": {"message": "Use an API token"}})
        self.assertIn("Use an API token (status code 400)", self._error(_response(400, body)))

    def test_answers_without_a_message(self):
        for body in ('{"error": "Unauthorized", "details": null}', "<html></html>", "[]"):
            error = self._error(_response(401, body, "Unauthorized"))
            self.assertIn("Unauthorized (status code 401)", error)

    def test_login_that_needs_one_more_step(self):
        self.assertIn("API token", self._error(_response(200, '{"code": {}}')))


if __name__ == "__main__":
    unittest.main()
