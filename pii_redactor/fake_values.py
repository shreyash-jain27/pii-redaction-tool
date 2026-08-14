"""Consistent fake-value factory.

Every distinct real value maps to exactly one fake value for the lifetime of a
run, so the redacted document stays internally consistent: every occurrence of
"Kushal Hegde" becomes the same fictional person, every occurrence of a given
email becomes the same fictional email, and so on.

The mapping is:  (entity_type, normalised_original)  ->  fake value.

Faker is seeded so a given input always yields the same output, which makes the
redaction reproducible and the evaluation deterministic.
"""

from __future__ import annotations

import re
from typing import Callable, Dict, Tuple

from faker import Faker


class FakeValueFactory:
    def __init__(self, seed: int = 1234) -> None:
        # en_IN keeps names / phones / addresses in the same cultural register
        # as the source prospectus; en_US supplies SSN / credit-card generators.
        self._in = Faker("en_IN")
        self._us = Faker("en_US")
        self._in.seed_instance(seed)
        self._us.seed_instance(seed)

        self._cache: Dict[Tuple[str, str], str] = {}
        self._generators: Dict[str, Callable[[str], str]] = {
            "PERSON": lambda original: self._in.name(),
            "EMAIL_ADDRESS": self._fake_email,
            "PHONE_NUMBER": self._fake_phone,
            "IP_ADDRESS": lambda original: self._in.ipv4_public(),
            "CREDIT_CARD": lambda original: self._us.credit_card_number(),
            "US_SSN": lambda original: self._us.ssn(),
            "IN_PAN": self._fake_pan,
            "ORGANIZATION": lambda original: self._fake_company(),
            "LOCATION": lambda original: self._in.city(),
            "IN_ADDRESS_PIN": self._fake_pin,
            "DATE_OF_BIRTH": lambda original: self._in.date_of_birth().strftime(
                "%d %B %Y"
            ),
            "URL": self._fake_url,
        }

    # -- public API -------------------------------------------------------- #
    def supported(self) -> Tuple[str, ...]:
        return tuple(self._generators)

    def fake_for(self, entity_type: str, original: str) -> str:
        """Return a stable fake value for ``original`` of ``entity_type``."""
        key = (entity_type, self._normalise(original))
        if key not in self._cache:
            gen = self._generators.get(entity_type)
            self._cache[key] = gen(original) if gen else f"<{entity_type}>"
        return self._cache[key]

    def operator_callable(self, entity_type: str) -> Callable[[str], str]:
        """Return a ``lambda text -> fake`` for Presidio's custom operator."""
        return lambda text: self.fake_for(entity_type, text)

    # -- generators with light structure preservation ---------------------- #
    def _fake_email(self, original: str) -> str:
        # Keep the shape "first.last@domain" that most source emails use.
        return self._in.ascii_email()

    def _fake_phone(self, original: str) -> str:
        digits = re.sub(r"\D", "", original)
        if original.strip().startswith("+91") or digits.startswith("91"):
            return "+91 " + self._in.numerify("##### #####")
        return self._in.phone_number()

    def _fake_pan(self, original: str) -> str:
        return (
            self._in.lexify("?????", letters="ABCDEFGHIJKLMNOPQRSTUVWXYZ")
            + self._in.numerify("####")
            + self._in.lexify("?", letters="ABCDEFGHIJKLMNOPQRSTUVWXYZ")
        )

    def _fake_pin(self, original: str) -> str:
        # Preserve the "### ###" vs "######" spacing of the original.
        pin = self._in.numerify("#####")
        pin = self._in.random_int(1, 9) * 100000 + int(self._in.numerify("#####"))
        return f"{pin // 1000} {pin % 1000:03d}" if " " in original else str(pin)

    def _fake_company(self) -> str:
        return self._in.company()

    def _fake_url(self, original: str) -> str:
        host = self._in.domain_name()
        low = original.lower()
        if low.startswith("http"):
            scheme = "https://" if low.startswith("https") else "http://"
            return f"{scheme}www.{host}/"
        if low.startswith("www."):
            return f"www.{host}"
        return host

    @staticmethod
    def _normalise(value: str) -> str:
        return re.sub(r"\s+", " ", value).strip().lower()
