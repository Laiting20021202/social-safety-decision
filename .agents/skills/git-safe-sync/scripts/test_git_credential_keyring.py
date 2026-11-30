import importlib.util
from pathlib import Path
import unittest
from unittest.mock import Mock

spec = importlib.util.spec_from_file_location("credential_helper", Path(__file__).with_name("git_credential_keyring.py"))
helper = importlib.util.module_from_spec(spec)
spec.loader.exec_module(helper)


class CredentialScopeTests(unittest.TestCase):
    def setUp(self):
        self.fields = {"protocol": "https", "host": "github.com",
                       "path": "Laiting20021202/social-safety-decision.git", "username": "laiting20021202"}
        self.backend = Mock()
        self.backend.lookup.return_value = "unit-test-secret"
        self.factory = Mock(return_value=self.backend)

    def test_only_exact_repository_can_receive_credential(self):
        for change in ({"protocol": "http"}, {"host": "github.com.example.invalid"},
                       {"path": "Laiting20021202/different-repo"}, {"username": "another-user"},
                       {"path": ""}):
            with self.subTest(change=change):
                self.assertEqual(helper.handle("get", {**self.fields, **change}, self.factory), {})
        self.factory.assert_not_called()

    def test_git_suffix_and_case_resolve_same_entry(self):
        result = helper.handle("get", self.fields, self.factory)
        self.assertEqual(result, {"username": "laiting20021202", "password": "unit-test-secret"})
        canonical = {**self.fields, "path": "laiting20021202/social-safety-decision"}
        self.assertEqual(helper.attributes(self.fields), helper.attributes(canonical))

    def test_store_and_erase_return_no_secret(self):
        fields = {**self.fields, "password": "unit-test-secret"}
        self.assertEqual(helper.handle("store", fields, self.factory), {})
        self.backend.store.assert_called_once_with(helper.attributes(fields), "unit-test-secret")
        self.assertEqual(helper.handle("erase", self.fields, self.factory), {})
        self.backend.erase.assert_called_once_with(helper.attributes(self.fields))

    def test_empty_secret_and_unknown_operation_do_not_touch_keyring(self):
        self.assertEqual(helper.handle("store", self.fields, self.factory), {})
        self.assertEqual(helper.handle("list-all", self.fields, self.factory), {})
        self.factory.assert_not_called()

    def test_protocol_injection_from_stored_secret_is_rejected(self):
        self.backend.lookup.return_value = "test\nusername=other"
        self.assertEqual(helper.handle("get", self.fields, self.factory), {})


if __name__ == "__main__":
    unittest.main()
