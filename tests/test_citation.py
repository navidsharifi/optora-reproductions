"""Tests that `CITATION.cff` agrees with the metadata and pages it repeats.

The installed distribution metadata comes from `pyproject.toml`, so it is the
reference for the title, abstract, license and URLs. The Optora DOI under
`references` must be the one the README badge links to.
"""

import re
from importlib.metadata import PackageMetadata, metadata
from pathlib import Path
from typing import Any

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
CITATION = ROOT / "CITATION.cff"
README = ROOT / "README.md"
ORCID = re.compile(r"https://orcid\.org/(?P<digits>\d{4}-\d{4}-\d{4}-\d{3}[\dX])")
ZENODO_DOI = re.compile(r"10\.5281/zenodo\.(?P<record>\d+)")
ZENODO_RECORD = re.compile(r"zenodo\.(?P<record>\d+)")


@pytest.fixture(scope="module")
def citation() -> dict[str, Any]:
    """Return the parsed `CITATION.cff`."""
    parsed: dict[str, Any] = yaml.safe_load(CITATION.read_text(encoding="utf-8"))
    return parsed


@pytest.fixture(scope="module")
def package() -> PackageMetadata:
    """Return the installed `optora-reproductions` distribution metadata."""
    return metadata("optora-reproductions")


@pytest.fixture(scope="module")
def optora(citation: dict[str, Any]) -> dict[str, Any]:
    """Return the reference entry that cites the Optora library."""
    entries: list[dict[str, Any]] = [
        ref for ref in citation["references"] if ref["title"] == "Optora"
    ]
    assert len(entries) == 1
    return entries[0]


def orcid_check_digit(digits: str) -> str:
    """Return the ISO 7064 MOD 11-2 check character of 15 ORCID digits."""
    total = 0
    for digit in digits:
        total = (total + int(digit)) * 2
    remainder = (12 - total % 11) % 11
    return "X" if remainder == 10 else str(remainder)


def test_declares_the_required_keys(citation: dict[str, Any]) -> None:
    assert citation["cff-version"] == "1.2.0"
    assert citation["type"] == "software"
    assert citation["message"]
    assert citation["authors"]


@pytest.mark.parametrize(
    ("identifier", "check"),
    [("0000-0002-1825-0097", "7"), ("0000-0002-1694-233X", "X")],
)
def test_orcid_check_digit_matches_published_examples(
    identifier: str, check: str
) -> None:
    assert orcid_check_digit(identifier.replace("-", "")[:15]) == check


def test_every_author_is_a_person_or_an_entity(
    citation: dict[str, Any], optora: dict[str, Any]
) -> None:
    for author in citation["authors"] + optora["authors"]:
        assert {"family-names", "given-names"} <= author.keys() or "name" in author


def test_every_orcid_is_a_valid_identifier(
    citation: dict[str, Any], optora: dict[str, Any]
) -> None:
    authors = citation["authors"] + optora["authors"]
    orcids = [author["orcid"] for author in authors if "orcid" in author]

    assert orcids, "at least one author must carry an ORCID iD"
    for orcid in orcids:
        match = ORCID.fullmatch(orcid)
        assert match, f"{orcid} is not an https://orcid.org/ iD"
        digits = match.group("digits").replace("-", "")
        assert orcid_check_digit(digits[:15]) == digits[15], f"{orcid} checksum"


def test_title_and_abstract_match_the_package(
    citation: dict[str, Any], package: PackageMetadata
) -> None:
    assert citation["title"] == package["Name"]
    assert citation["abstract"] == package["Summary"]


def test_license_matches_the_package(
    citation: dict[str, Any], package: PackageMetadata
) -> None:
    assert citation["license"] == package["License-Expression"]


def test_urls_match_the_package(
    citation: dict[str, Any], optora: dict[str, Any], package: PackageMetadata
) -> None:
    urls = dict(entry.split(", ", 1) for entry in package.get_all("Project-URL", []))

    assert citation["repository-code"] == urls["Repository"]
    assert citation["url"].startswith(urls["Documentation"])
    assert optora["repository-code"] == urls["Optora"]
    assert optora["url"] == urls["Documentation"]


def test_readme_badge_cites_the_optora_doi(optora: dict[str, Any]) -> None:
    # The badge URL-encodes the slash, so compare Zenodo record numbers.
    match = ZENODO_DOI.fullmatch(str(optora["doi"]))
    assert match, optora["doi"]
    text = README.read_text(encoding="utf-8")

    assert f"https://doi.org/{optora['doi']}" in text
    assert {m.group("record") for m in ZENODO_RECORD.finditer(text)} == {
        match.group("record")
    }


def test_version_is_absent(citation: dict[str, Any]) -> None:
    # The repository has no releases, so a version or date would be invented.
    assert "version" not in citation
    assert "date-released" not in citation
