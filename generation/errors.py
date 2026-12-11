"""
generation/errors.py

One error type for "the LLM could not answer", so every query mode fails the
same way: a short message for the user and the right HTTP status, never the
provider's raw error text (which can include quota and project details).
"""


class LLMError(RuntimeError):
    """The language model call failed. str(err) is safe to show to users."""

    def __init__(self, message: str, rate_limited: bool = False):
        super().__init__(message)
        self.rate_limited = rate_limited

    @property
    def status_code(self) -> int:
        return 429 if self.rate_limited else 503


RATE_LIMIT_MESSAGE = "The AI service is at its usage limit right now. Please try again in a little while."
UNAVAILABLE_MESSAGE = "The AI service could not answer just now. Please try again."


def is_rate_limited(err: BaseException) -> bool:
    text = str(err).lower()
    return any(s in text for s in ("429", "quota", "rate limit", "resource_exhausted", "resource exhausted"))


def is_transient(err: BaseException) -> bool:
    text = str(err).lower()
    return any(s in text for s in ("503", "504", "overloaded", "high demand", "unavailable", "deadline"))


def to_llm_error(err: BaseException) -> LLMError:
    if isinstance(err, LLMError):
        return err
    if is_rate_limited(err):
        return LLMError(RATE_LIMIT_MESSAGE, rate_limited=True)
    return LLMError(UNAVAILABLE_MESSAGE)
