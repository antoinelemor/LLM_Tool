"""Opt-in validation of the original model reply and saved annotation cells."""
from functools import lru_cache
import json
import math
from pathlib import Path

from jsonschema import Draft202012Validator
from jsonschema.exceptions import SchemaError


class InvalidAnnotation(ValueError):
    """A response failed validation and must not count as completed."""


def _object(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise InvalidAnnotation("duplicate JSON key")
    return result


def _number(value):
    number = float(value)
    if not math.isfinite(number):
        raise InvalidAnnotation("non-finite JSON number")
    return number


def _parse(value):
    if not isinstance(value, str) or not value.strip():
        raise InvalidAnnotation("blank reply")
    try:
        payload = json.loads(value, object_pairs_hook=_object, parse_constant=_number, parse_float=_number)
        if not isinstance(payload, dict) or not payload:
            raise InvalidAnnotation("expected a nonempty JSON object")
        # An escaped, isolated surrogate parses in Python but cannot be written to UTF-8.
        json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
        return payload
    except InvalidAnnotation:
        raise
    except (ValueError, RecursionError) as exc:
        raise InvalidAnnotation("invalid JSON or Unicode") from exc


def _check_local(schema):
    if isinstance(schema, list):
        for item in schema:
            _check_local(item)
    elif isinstance(schema, dict):
        if any(key in schema for key in ("$ref", "$dynamicRef", "$recursiveRef")):
            raise ValueError("Use a self-contained schema with inline rules")
        for value in schema.values():
            _check_local(value)


@lru_cache(maxsize=64)
def _validator(encoded):
    schema = json.loads(encoded)
    _check_local(schema)
    try:
        Draft202012Validator.check_schema(schema)
    except SchemaError as exc:
        raise ValueError(f"Invalid response schema: {exc.message}") from exc
    return Draft202012Validator(schema)


def validator(schema):
    if not isinstance(schema, dict):
        raise ValueError("Expected a JSON Schema object")
    return _validator(json.dumps(schema, sort_keys=True, allow_nan=False))


def load_schema(path, keys):
    """Store the schema itself in metadata so resume needs no external file."""
    if path:
        schema = _parse(Path(path).expanduser().read_text(encoding="utf-8-sig"))
    else:
        schema = {"type": "object", "minProperties": 1}
        if keys:
            schema.update(properties={key: {} for key in keys},
                          required=list(dict.fromkeys(keys)), additionalProperties=False)
    validator(schema)
    return schema


def enabled(prompts):
    return any(p.get("response_schema") is not None for p in prompts or [])


def check_prompts(prompts):
    """Ensure merged outputs can be split unambiguously on a later resume."""
    if not enabled(prompts):
        return
    seen = set()
    for prompt in prompts:
        schema = prompt.get("response_schema")
        validator(schema)
        keys = prompt.get("expected_keys") or []
        if len(prompts) > 1 and not keys:
            raise ValueError("Each validated prompt needs declared keys in multi-prompt mode")
        prefix = prompt.get("prefix") or ""
        for key in keys:
            name = f"{prefix}_{key}" if prefix else key
            if name in seen:
                raise ValueError("Overlapping response keys. Use distinct prompt prefixes.")
            seen.add(name)


def _check(payload, prompt):
    keys = prompt.get("expected_keys") or []
    if keys and set(payload) != set(keys):
        raise InvalidAnnotation("missing or unexpected response fields")
    error = next(validator(prompt["response_schema"]).iter_errors(payload), None)
    if error:
        location = ".".join(map(str, error.path)) or "root"
        raise InvalidAnnotation(f"{location} failed {error.validator}")


def validate_reply(value, prompt):
    """Reject lossy repairs before filtering keys or filling absent values."""
    payload = _parse(value)
    _check(payload, prompt)
    keys = prompt.get("expected_keys") or payload.keys()
    return json.dumps({key: payload[key] for key in keys}, ensure_ascii=False, allow_nan=False)


def valid_saved(value, prompts):
    """Check the final, potentially prefixed, serialized annotation."""
    try:
        payload = _parse(value)
        if len(prompts) == 1 and not prompts[0].get("prefix"):
            _check(payload, prompts[0])
            return True
        remaining = dict(payload)
        for prompt in prompts:
            prefix = prompt.get("prefix") or ""
            stem = f"{prefix}_" if prefix else ""
            keys = prompt.get("expected_keys") or [key[len(stem):] for key in remaining if key.startswith(stem)]
            part = {key: remaining.pop(stem + key) for key in keys}
            if not part:
                return False
            _check(part, prompt)
        return not remaining
    except (InvalidAnnotation, KeyError):
        return False


def completed_mask(values, prompts):
    if enabled(prompts):
        check_prompts(prompts)
        return values.map(lambda value: valid_saved(value, prompts)).astype(bool)
    return values.notna() & values.astype(str).str.strip().ne("") & values.astype(str).ne("nan")
