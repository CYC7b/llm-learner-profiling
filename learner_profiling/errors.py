#!/usr/bin/env python3
"""Shared exception types that do not depend on any schema family."""


class InfrastructureFailure(Exception):
    """A backend or scheduler fault that is not a model-quality result."""

    def __init__(self, code, message, retryable=True):
        super().__init__(message)
        self.code = code
        self.message = message
        self.retryable = retryable
