from idextract.parsers import normalize_date, normalize_document_number, normalize_sex
from idextract.standards.mrz.checksum import compute_check_digit


def test_mrz_check_digit() -> None:
    assert compute_check_digit("L898902C3") == "6"


def test_mrz_date_normalization() -> None:
    assert normalize_date("740812", mrz=True)[0] == "1974-08-12"


def test_mrz_expiry_and_issue_dates_use_2000_century() -> None:
    assert normalize_date("330114", mrz=True, mrz_field="date_of_expiry")[0] == "2033-01-14"
    assert normalize_date("990101", mrz=True, mrz_field="date_of_issue")[0] == "2099-01-01"


def test_ambiguous_numeric_date_not_forced() -> None:
    value, warnings = normalize_date("03/04/2001")
    assert value is None
    assert "ambiguous_numeric_date" in warnings


def test_sex_normalization_requires_explicit_marker() -> None:
    assert normalize_sex("Female") == "F"
    assert normalize_sex("Aisha") is None


def test_document_number_preserves_leading_zeroes() -> None:
    assert normalize_document_number(" 001234AB ") == "001234AB"
