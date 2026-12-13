"""Scripted fake Groq client for offline agent tests."""
from types import SimpleNamespace


class FakeToolCall:
    def __init__(self, call_id, name, arguments):
        self.id = call_id
        self.function = SimpleNamespace(name=name, arguments=arguments)

    def model_dump(self, exclude_none=False):
        return {"id": self.id, "type": "function",
                "function": {"name": self.function.name, "arguments": self.function.arguments}}


def message(content=None, tool_calls=None):
    return SimpleNamespace(content=content, tool_calls=tool_calls or None)


def tool_call_message(name, arguments="{}", call_id="call_1"):
    return message(tool_calls=[FakeToolCall(call_id, name, arguments)])


def completion(msg, prompt_tokens=11, completion_tokens=7):
    return SimpleNamespace(choices=[SimpleNamespace(message=msg)],
                           usage=SimpleNamespace(prompt_tokens=prompt_tokens, completion_tokens=completion_tokens))


class FakeHTTPError(Exception):
    def __init__(self, status_code, text="error", retry_after=None):
        super().__init__(text)
        self.status_code = status_code
        headers = {"retry-after": str(retry_after)} if retry_after is not None else {}
        self.response = SimpleNamespace(headers=headers)


class FakeClient:
    """Pops one scripted item per chat.completions.create call (a message or an Exception)."""

    def __init__(self, script):
        self.script = list(script)
        self.calls = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        if not self.script:
            raise AssertionError("FakeClient script exhausted")
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        return completion(item)
