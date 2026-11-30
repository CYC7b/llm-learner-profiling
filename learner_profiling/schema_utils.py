#!/usr/bin/env python3
"""Shared JSON-Schema helpers that do not depend on any particular schema family."""


def project_schema(node, drop):
    """Drop named keywords from a schema tree, leaving the original untouched."""
    if isinstance(node, dict):
        return {key: project_schema(value, drop) for key, value in node.items() if key not in drop}
    if isinstance(node, list):
        return [project_schema(value, drop) for value in node]
    return node
