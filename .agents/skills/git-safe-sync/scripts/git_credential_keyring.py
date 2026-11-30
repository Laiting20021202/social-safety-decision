#!/usr/bin/python3
"""Git credential helper scoped to this repository; secrets live in libsecret.

Use only through Git's credential protocol. `get` writes a secret to Git's
private pipe, so never run it directly with output visible in a terminal/log.
"""
import sys

ACCOUNT = "laiting20021202"
REPOSITORY = "laiting20021202/social-safety-decision"


def attributes(fields):
    path = fields.get("path", "").strip("/").lower()
    if path.endswith(".git"):
        path = path[:-4]
    if (fields.get("protocol") != "https" or fields.get("host", "").lower() != "github.com"
            or path != REPOSITORY or fields.get("username", ACCOUNT).lower() != ACCOUNT):
        return None
    return {"protocol": "https", "host": "github.com", "path": REPOSITORY, "username": ACCOUNT}


class Keyring:
    def __init__(self):
        import gi
        gi.require_version("Secret", "1")
        from gi.repository import Secret
        self.api = Secret
        service = Secret.Service.get_sync(Secret.ServiceFlags.OPEN_SESSION, None)
        collection = Secret.Collection.for_alias_sync(service, "default", Secret.CollectionFlags.NONE, None)
        if not collection or collection.get_locked():
            raise RuntimeError("keyring unavailable")
        self.schema = Secret.Schema.new("org.openarm.GitCredentials", Secret.SchemaFlags.NONE,
                                       {key: Secret.SchemaAttributeType.STRING
                                        for key in ("protocol", "host", "path", "username")})

    def lookup(self, attrs):
        return self.api.password_lookup_sync(self.schema, attrs, None)

    def store(self, attrs, password):
        if not self.api.password_store_sync(self.schema, attrs, self.api.COLLECTION_DEFAULT,
                                           "GitHub: social-safety-decision (laiting20021202)", password, None):
            raise RuntimeError("credential storage failed")

    def erase(self, attrs):
        self.api.password_clear_sync(self.schema, attrs, None)


def handle(operation, fields, backend_factory=Keyring):
    attrs = attributes(fields)
    if not attrs or operation not in ("get", "store", "erase"):
        return {}
    if operation == "store" and not fields.get("password"):
        return {}
    backend = backend_factory()
    if operation == "get":
        password = backend.lookup(attrs)
        if password and "\n" not in password and "\r" not in password:
            return {"username": ACCOUNT, "password": password}
    elif operation == "store":
        backend.store(attrs, fields["password"])
    elif operation == "erase":
        backend.erase(attrs)
    return {}


def main():
    if len(sys.argv) != 2:
        return 1
    fields = {}
    size = 0
    for line in sys.stdin:
        size += len(line)
        if size > 16384:
            return 1
        line = line.rstrip("\r\n")
        if not line:
            break
        key, separator, value = line.partition("=")
        if separator:
            fields[key] = value
    try:
        result = handle(sys.argv[1], fields)
        for key, value in result.items():
            sys.stdout.write(key + "=" + value + "\n")
        return 0
    except Exception:
        # Do not include exception/input text that could contain a credential.
        sys.stderr.write("Project credential keyring unavailable; no credential returned.\n")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
