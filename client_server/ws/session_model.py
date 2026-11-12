"""Dispatch model calls to state owned by a single evaluation."""

from __future__ import annotations

from typing import Any, Callable

from client_server.ws.model_server import CURRENT_EVALUATION_ID


class SessionModel:
    def __init__(self, base_model: Any, create_model: Callable[[], Any]) -> None:
        self._base_model = base_model
        self._create_model = create_model
        self._sessions: dict[str, Any] = {}
        self._base_claimed = False

    def _session(self) -> Any:
        session_id = CURRENT_EVALUATION_ID.get()
        if session_id not in self._sessions:
            factory = getattr(self._base_model, "new_evaluation", None)
            if callable(factory):
                model = factory()
            elif not self._base_claimed:
                model = self._base_model
                self._base_claimed = True
            else:
                # An adapter without a session factory owns its entire model.
                model = self._create_model()
            self._sessions[session_id] = model
        return self._sessions[session_id]

    def close_evaluation(self) -> None:
        self._sessions.pop(CURRENT_EVALUATION_ID.get(), None)

    def __getattr__(self, name: str) -> Any:
        member = getattr(self._base_model, name)
        if not callable(member):
            return member

        # Resolve the session inside the server's serialized model invocation.
        def dispatch(*args: Any, **kwargs: Any) -> Any:
            return getattr(self._session(), name)(*args, **kwargs)

        return dispatch
