"""Structured contract failures. These do not execute experiments."""


def invalid(message: str) -> None:
    raise ValueError(message)


class ContractViolation(Exception):
    """A strict contract rejection with an accepted diagnostic code."""

    def __init__(self, code: str, message: str) -> None:
        self.code = code
        self.message = message
        super().__init__(f"{code}: {message}")
