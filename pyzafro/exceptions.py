"""Exception hierarchy.

This is the entire error contract a consumer needs. Home Assistant maps it as:

    ZafroAuthError        -> ConfigEntryAuthFailed   (reauth flow)
    ZafroConnectionError  -> ConfigEntryNotReady     (transient)
    ZafroBrokerRefusedError -> ConfigEntryNotReady   (needs a fix, not a retry)
    ZafroTimeoutError     -> ConfigEntryNotReady
    ZafroUnsupportedError -> ServiceValidationError

An expired token is refreshed silently inside the library and must never surface as
ZafroAuthError, or every consumer would see a spurious reauth prompt once a week.
"""

from __future__ import annotations


class ZafroError(Exception):
    """Base class for every error raised by this library."""


class ZafroAuthError(ZafroError):
    """The credentials themselves are bad. Refreshing will not help."""


class ZafroConnectionError(ZafroError):
    """A transient transport failure. Retrying is reasonable."""


class ZafroBrokerRefusedError(ZafroError):
    """The MQTT broker refused the connection, and retrying it will not help.

    Not ZafroAuthError: the account password was accepted, and the broker's
    credentials come from the cloud API. Asking the user for their password again
    would not fix it. The cause is on the broker's side or in this library: a refused
    client id, for example.
    """


class ZafroTimeoutError(ZafroConnectionError):
    """The device or server did not answer in time."""


class ZafroApiError(ZafroError):
    """The REST envelope returned a non-zero code that is not an auth failure."""

    def __init__(self, code: int, message: str) -> None:
        """Record the body-level code and message."""
        super().__init__(f"API error {code}: {message}")
        self.code = code
        self.message = message


class ZafroUnsupportedError(ZafroError):
    """The caller asked for a feature this device does not have."""
