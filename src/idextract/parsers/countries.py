from __future__ import annotations

try:
    import pycountry
except ModuleNotFoundError:  # pragma: no cover - exercised only without project deps
    pycountry = None  # type: ignore[assignment]

COMMON_ALPHA3 = {
    "USA",
    "GBR",
    "NGA",
    "CAN",
    "AUS",
    "IND",
    "ZAF",
    "GHA",
    "KEN",
}

COMMON_NAMES = {
    "UNITED STATES": "USA",
    "UNITED KINGDOM": "GBR",
    "NIGERIA": "NGA",
    "CANADA": "CAN",
    "AUSTRALIA": "AUS",
    "INDIA": "IND",
    "SOUTH AFRICA": "ZAF",
    "GHANA": "GHA",
    "KENYA": "KEN",
}


def normalize_country(raw: str) -> str | None:
    text = raw.strip()
    if not text:
        return None
    if pycountry is None:
        upper = text.upper()
        if upper in COMMON_ALPHA3:
            return upper
        return COMMON_NAMES.get(upper)
    if len(text) in {2, 3}:
        country = pycountry.countries.get(alpha_2=text.upper()) or pycountry.countries.get(
            alpha_3=text.upper()
        )
        return getattr(country, "alpha_3", None) if country else text.upper()
    try:
        country = pycountry.countries.lookup(text)
    except LookupError:
        return None
    return country.alpha_3
