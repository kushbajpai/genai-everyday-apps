from __future__ import annotations

import pytest

from m10_llmops_guardrails.pii import PIIRedactor, PIIType, iban_valid, luhn_valid, restore


@pytest.fixture()
def redactor() -> PIIRedactor:
    return PIIRedactor()


@pytest.mark.parametrize(
    ("number", "valid"),
    [("4111 1111 1111 1111", True), ("4111-1111-1111-1112", False), ("5500 0000 0000 0004", True), ("1234", False)],
)
def test_luhn(number: str, valid: bool) -> None:
    assert luhn_valid(number) is valid


@pytest.mark.parametrize(
    ("iban", "valid"),
    [("GB82 WEST 1234 5698 7654 32", True), ("DE89370400440532013000", True), ("GB82 WEST 1234 5698 7654 33", False)],
)
def test_iban(iban: str, valid: bool) -> None:
    assert iban_valid(iban) is valid


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("mail me at jane.doe@example.com", PIIType.EMAIL),
        ("call (415) 555-0134 today", PIIType.PHONE),
        ("call +1 415 555 0134 today", PIIType.PHONE),
        ("ssn 123-45-6789", PIIType.SSN),
        ("card 4111 1111 1111 1111 exp 12/29", PIIType.CREDIT_CARD),
        ("iban GB82 WEST 1234 5698 7654 32 please", PIIType.IBAN),
        ("key sk-ant-api03-AbCdEfGhIjKlMnOpQrStUvWx", PIIType.API_KEY),
        ("aws AKIAIOSFODNN7EXAMPLE", PIIType.API_KEY),
        ("api_key = 'zx81QwErTy12345678'", PIIType.API_KEY),
    ],
)
def test_detects_each_type(redactor: PIIRedactor, text: str, expected: PIIType) -> None:
    types = [m.pii_type for m in redactor.detect(text)]
    assert types == [expected]


def test_invalid_card_and_order_ids_are_not_pii(redactor: PIIRedactor) -> None:
    assert redactor.detect("card 4111 1111 1111 1112 and order A-10234, ssn 000-12-3456") == []


def test_card_is_not_misread_as_phone(redactor: PIIRedactor) -> None:
    matches = redactor.detect("4111 1111 1111 1111")
    assert [m.pii_type for m in matches] == [PIIType.CREDIT_CARD]


def test_redaction_is_stable_and_reversible(redactor: PIIRedactor) -> None:
    text = "From a@b.co to c@d.co, cc a@b.co"
    result = redactor.redact(text)
    assert result.text == "From [EMAIL_1] to [EMAIL_2], cc [EMAIL_1]"
    assert result.counts == {"EMAIL": 3}
    assert restore(result.text, result.mapping) == text


def test_mapping_never_serialised(redactor: PIIRedactor) -> None:
    result = redactor.redact("ssn 123-45-6789")
    dumped = result.model_dump_json()
    assert "123-45-6789" not in dumped
    assert "123-45-6789" not in repr(result)


def test_secret_flag(redactor: PIIRedactor) -> None:
    assert redactor.redact("token ghp_" + "a" * 36).has_secrets
    assert not redactor.redact("a@b.co").has_secrets
