"""Logfire setup, so every run shows what the models thought, searched for and jumped to.

Without a `LOGFIRE_TOKEN` nothing is sent anywhere, so the CLI works unchanged offline.
"""

import logfire


def configure_logfire() -> None:
    # Console output is off: the CLI prints the notes to stdout and must stay pipeable.
    logfire.configure(service_name='talk-notes', send_to_logfire='if-token-present', console=False)
    # Records every agent run, model request, thinking part, built-in tool call (Gemini's
    # video seeks and Google searches) and validation retry as spans.
    logfire.instrument_pydantic_ai()
