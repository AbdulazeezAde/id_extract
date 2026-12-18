from __future__ import annotations

from idextract.parsers.dates import normalize_date
from idextract.schemas.mrz import MRZCheckDigit, MRZResult
from idextract.standards.mrz.checksum import compute_check_digit


def _clean_name(value: str) -> tuple[str | None, str | None]:
    parts = value.split("<<", 1)
    surname = parts[0].replace("<", " ").strip() or None
    given = parts[1].replace("<", " ").strip() if len(parts) > 1 else None
    return surname, given or None


def _check(field: str, value: str, expected: str) -> MRZCheckDigit:
    actual = compute_check_digit(value)
    return MRZCheckDigit(field=field, expected=expected, actual=actual, valid=actual == expected)


def parse_mrz(lines: list[str]) -> MRZResult | None:
    normalized = [line.strip().replace(" ", "").upper() for line in lines]
    if len(normalized) == 2 and all(len(line) == 44 for line in normalized):
        return _parse_td3(normalized)
    if len(normalized) == 2 and all(len(line) == 36 for line in normalized):
        return _parse_td2(normalized)
    if len(normalized) == 3 and all(len(line) == 30 for line in normalized):
        return _parse_td1(normalized)
    return None


def _parse_td3(lines: list[str]) -> MRZResult:
    line1, line2 = lines
    surname, given_names = _clean_name(line1[5:44])
    checks = [
        _check("document_number", line2[0:9], line2[9]),
        _check("date_of_birth", line2[13:19], line2[19]),
        _check("date_of_expiry", line2[21:27], line2[27]),
    ]
    dob, _ = normalize_date(line2[13:19], mrz=True, mrz_field="date_of_birth")
    expiry, _ = normalize_date(line2[21:27], mrz=True, mrz_field="date_of_expiry")
    return MRZResult(
        format="TD3",
        raw_lines=lines,
        document_type=line1[0],
        issuing_country=line1[2:5].replace("<", "") or None,
        document_number=line2[0:9].replace("<", ""),
        nationality=line2[10:13].replace("<", "") or None,
        date_of_birth=dob,
        sex=line2[20].replace("<", "U"),
        date_of_expiry=expiry,
        surname=surname,
        given_names=given_names,
        optional_data=line2[28:42].replace("<", "") or None,
        checks=checks,
        composite_check_valid=None,
        confidence=0.95 if all(check.valid for check in checks) else 0.65,
    )


def _parse_td2(lines: list[str]) -> MRZResult:
    line1, line2 = lines
    surname, given_names = _clean_name(line1[5:36])
    checks = [
        _check("document_number", line2[0:9], line2[9]),
        _check("date_of_birth", line2[13:19], line2[19]),
        _check("date_of_expiry", line2[21:27], line2[27]),
    ]
    dob, _ = normalize_date(line2[13:19], mrz=True, mrz_field="date_of_birth")
    expiry, _ = normalize_date(line2[21:27], mrz=True, mrz_field="date_of_expiry")
    return MRZResult(
        format="TD2",
        raw_lines=lines,
        document_type=line1[0],
        issuing_country=line1[2:5].replace("<", "") or None,
        document_number=line2[0:9].replace("<", ""),
        nationality=line2[10:13].replace("<", "") or None,
        date_of_birth=dob,
        sex=line2[20].replace("<", "U"),
        date_of_expiry=expiry,
        surname=surname,
        given_names=given_names,
        optional_data=line2[28:35].replace("<", "") or None,
        checks=checks,
        confidence=0.95 if all(check.valid for check in checks) else 0.65,
    )


def _parse_td1(lines: list[str]) -> MRZResult:
    line1, line2, line3 = lines
    surname, given_names = _clean_name(line3)
    checks = [
        _check("document_number", line1[5:14], line1[14]),
        _check("date_of_birth", line2[0:6], line2[6]),
        _check("date_of_expiry", line2[8:14], line2[14]),
    ]
    dob, _ = normalize_date(line2[0:6], mrz=True, mrz_field="date_of_birth")
    expiry, _ = normalize_date(line2[8:14], mrz=True, mrz_field="date_of_expiry")
    return MRZResult(
        format="TD1",
        raw_lines=lines,
        document_type=line1[0:2].replace("<", "") or None,
        issuing_country=line1[2:5].replace("<", "") or None,
        document_number=line1[5:14].replace("<", ""),
        date_of_birth=dob,
        sex=line2[7].replace("<", "U"),
        date_of_expiry=expiry,
        nationality=line2[15:18].replace("<", "") or None,
        surname=surname,
        given_names=given_names,
        optional_data=(line1[15:30] + line2[18:29]).replace("<", "") or None,
        checks=checks,
        confidence=0.95 if all(check.valid for check in checks) else 0.65,
    )
