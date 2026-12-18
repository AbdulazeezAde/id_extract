from __future__ import annotations

from pydantic import BaseModel


class OntologyField(BaseModel):
    field_id: str
    descriptions: list[str]
    expected_value_types: list[str]
    cardinality: str
    allow_multiline: bool
    identity_critical: bool


CANONICAL_FIELDS = {
    "full_name",
    "surname",
    "given_names",
    "middle_name",
    "date_of_birth",
    "place_of_birth",
    "sex",
    "nationality",
    "address",
    "document_number",
    "personal_number",
    "date_of_issue",
    "date_of_expiry",
    "issuing_country",
    "issuing_authority",
    "document_type",
    "height",
    "blood_group",
}


ONTOLOGY = {
    "surname": OntologyField(
        field_id="surname",
        descriptions=["surname", "last name", "family name"],
        expected_value_types=["name"],
        cardinality="single",
        allow_multiline=False,
        identity_critical=True,
    ),
    "given_names": OntologyField(
        field_id="given_names",
        descriptions=["given names", "first names", "forenames"],
        expected_value_types=["name"],
        cardinality="single",
        allow_multiline=False,
        identity_critical=True,
    ),
    "full_name": OntologyField(
        field_id="full_name",
        descriptions=["full name", "name of holder"],
        expected_value_types=["name"],
        cardinality="single",
        allow_multiline=False,
        identity_critical=True,
    ),
    "date_of_birth": OntologyField(
        field_id="date_of_birth",
        descriptions=["date of birth", "birth date", "dob"],
        expected_value_types=["date"],
        cardinality="single",
        allow_multiline=False,
        identity_critical=True,
    ),
    "document_number": OntologyField(
        field_id="document_number",
        descriptions=["document number", "id number", "passport number", "licence number"],
        expected_value_types=["identifier"],
        cardinality="single",
        allow_multiline=False,
        identity_critical=True,
    ),
    "sex": OntologyField(
        field_id="sex",
        descriptions=["sex", "gender"],
        expected_value_types=["sex"],
        cardinality="single",
        allow_multiline=False,
        identity_critical=False,
    ),
    "nationality": OntologyField(
        field_id="nationality",
        descriptions=["nationality", "citizenship"],
        expected_value_types=["country"],
        cardinality="single",
        allow_multiline=False,
        identity_critical=False,
    ),
    "date_of_expiry": OntologyField(
        field_id="date_of_expiry",
        descriptions=["date of expiry", "expiry date", "expires"],
        expected_value_types=["date"],
        cardinality="single",
        allow_multiline=False,
        identity_critical=False,
    ),
    "date_of_issue": OntologyField(
        field_id="date_of_issue",
        descriptions=["date of issue", "issue date", "issued"],
        expected_value_types=["date"],
        cardinality="single",
        allow_multiline=False,
        identity_critical=False,
    ),
}
