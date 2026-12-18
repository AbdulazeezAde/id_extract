from idextract.standards.mrz.parser import parse_mrz


def test_td3_parser_extracts_fields() -> None:
    result = parse_mrz(
        [
            "P<UTOERIKSSON<<ANNA<MARIA<<<<<<<<<<<<<<<<<<<",
            "L898902C36UTO7408122F1204159ZE184226B<<<<<10",
        ]
    )

    assert result is not None
    assert result.format == "TD3"
    assert result.document_number == "L898902C3"
    assert result.date_of_birth == "1974-08-12"
    assert result.date_of_expiry == "2012-04-15"
    assert result.sex == "F"
    assert result.surname == "ERIKSSON"
    assert result.given_names == "ANNA MARIA"


def test_td3_expiry_uses_2000_century() -> None:
    result = parse_mrz(
        [
            "P<CANMARTIN<<SARAH<<<<<<<<<<<<<<<<<<<<<<<<<<",
            "P123456AA0CAN9008014F3301140<<<<<<<<<<<<<<<<",
        ]
    )

    assert result is not None
    assert result.date_of_birth == "1990-08-01"
    assert result.date_of_expiry == "2033-01-14"
