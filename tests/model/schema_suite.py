"""Structured output schema suite (M13), frozen before any constrained output was generated (DECISIONS).

Each case: a JSON schema and a prompt that asks for it. Every case runs greedy and with two sampled seeds
(temperature 0.7, top-p 0.95), max_tokens 512. Outputs are checked with tests/model/json_check.py, which
shares no code with xgrammar. A case that hits max_tokens is counted as "truncated", not as valid.
"""

from __future__ import annotations

PERSON = {
    "type": "object",
    "properties": {
        "name": {"type": "string"},
        "age": {"type": "integer", "minimum": 0, "maximum": 150},
        "email": {"type": "string", "pattern": "^[a-z0-9.]+@[a-z0-9]+\\.[a-z]{2,4}$"},
    },
    "required": ["name", "age", "email"],
    "additionalProperties": False,
}

CASES: list[tuple[str, dict, str]] = [
    ("flat_object", PERSON, "Invent a person and describe them as JSON with name, age and email."),
    (
        "nested_object",
        {
            "type": "object",
            "properties": {
                "company": {"type": "string"},
                "address": {
                    "type": "object",
                    "properties": {
                        "street": {"type": "string"},
                        "city": {"type": "string"},
                        "zip": {"type": "string", "pattern": "^[0-9]{5}$"},
                    },
                    "required": ["street", "city", "zip"],
                    "additionalProperties": False,
                },
                "ceo": PERSON,
            },
            "required": ["company", "address", "ceo"],
            "additionalProperties": False,
        },
        "Describe a fictional company with its address and its CEO as JSON.",
    ),
    (
        "array_of_objects",
        {
            "type": "object",
            "properties": {
                "items": {
                    "type": "array",
                    "minItems": 2,
                    "maxItems": 5,
                    "items": {
                        "type": "object",
                        "properties": {"sku": {"type": "string"}, "qty": {"type": "integer", "minimum": 1}},
                        "required": ["sku", "qty"],
                        "additionalProperties": False,
                    },
                }
            },
            "required": ["items"],
            "additionalProperties": False,
        },
        "Write a shopping order with two to five line items as JSON.",
    ),
    (
        "enum",
        {
            "type": "object",
            "properties": {
                "sentiment": {"enum": ["positive", "negative", "neutral"]},
                "confidence": {"type": "number", "minimum": 0, "maximum": 1},
            },
            "required": ["sentiment", "confidence"],
            "additionalProperties": False,
        },
        "Classify the sentiment of: 'The update fixed my crash, thanks!' Answer as JSON.",
    ),
    (
        "numbers",
        {
            "type": "object",
            "properties": {
                "celsius": {"type": "number"},
                "fahrenheit": {"type": "number"},
                "readings": {"type": "array", "items": {"type": "integer"}, "minItems": 3, "maxItems": 3},
            },
            "required": ["celsius", "fahrenheit", "readings"],
            "additionalProperties": False,
        },
        "Give a temperature in Celsius and Fahrenheit and three integer sensor readings, as JSON.",
    ),
    (
        "string_patterns",
        {
            "type": "object",
            "properties": {
                "date": {"type": "string", "pattern": "^[0-9]{4}-[0-9]{2}-[0-9]{2}$"},
                "time": {"type": "string", "pattern": "^[0-9]{2}:[0-9]{2}$"},
                "code": {"type": "string", "pattern": "^[A-Z]{3}-[0-9]{3}$"},
            },
            "required": ["date", "time", "code"],
            "additionalProperties": False,
        },
        "Create a flight booking with a date (YYYY-MM-DD), a time (HH:MM) and a code like ABC-123, as JSON.",
    ),
    (
        "booleans_and_null",
        {
            "type": "object",
            "properties": {
                "done": {"type": "boolean"},
                "blocked": {"type": "boolean"},
                "assignee": {"type": ["string", "null"]},
            },
            "required": ["done", "blocked", "assignee"],
            "additionalProperties": False,
        },
        "Describe the state of a task that nobody has picked up yet, as JSON.",
    ),
    (
        "array_of_enums",
        {
            "type": "object",
            "properties": {
                "tags": {
                    "type": "array",
                    "items": {"enum": ["bug", "feature", "docs", "test", "perf"]},
                    "minItems": 1,
                    "maxItems": 3,
                }
            },
            "required": ["tags"],
            "additionalProperties": False,
        },
        "Tag this issue: 'Speed up the tokenizer and add a benchmark.' Answer as JSON.",
    ),
    (
        "deep_nesting",
        {
            "type": "object",
            "properties": {
                "a": {
                    "type": "object",
                    "properties": {
                        "b": {
                            "type": "object",
                            "properties": {
                                "c": {"type": "array", "items": {"type": "string"}, "minItems": 1, "maxItems": 4}
                            },
                            "required": ["c"],
                            "additionalProperties": False,
                        }
                    },
                    "required": ["b"],
                    "additionalProperties": False,
                }
            },
            "required": ["a"],
            "additionalProperties": False,
        },
        "Return JSON with a.b.c set to a list of fruit names.",
    ),
    (
        "optional_fields",
        {
            "type": "object",
            "properties": {
                "title": {"type": "string"},
                "subtitle": {"type": "string"},
                "pages": {"type": "integer", "minimum": 1},
            },
            "required": ["title"],
            "additionalProperties": False,
        },
        "Describe a book as JSON. Include only the fields you are sure about.",
    ),
    (
        "unicode_strings",
        {
            "type": "object",
            "properties": {"word": {"type": "string"}, "language": {"type": "string"}},
            "required": ["word", "language"],
            "additionalProperties": False,
        },
        "Give the Japanese word for 'thank you' in Japanese script, and its language, as JSON.",
    ),
    (
        "top_level_array",
        {"type": "array", "items": {"type": "integer", "minimum": 1, "maximum": 100}, "minItems": 5, "maxItems": 5},
        "List five prime numbers below 100 as a JSON array.",
    ),
]

# json_object mode (any valid JSON object, no schema): prompts only.
JSON_OBJECT_PROMPTS = [
    "Return a JSON object describing today's weather in a made-up city.",
    "Return a JSON object with three keys of your choice.",
    "Summarize the plot of a fairy tale as a JSON object.",
    "Return a JSON object mapping three colors to their hex codes.",
]

SAMPLED = [(0.7, 0.95, 11), (0.7, 0.95, 22)]  # (temperature, top_p, seed)
MAX_TOKENS = 512
