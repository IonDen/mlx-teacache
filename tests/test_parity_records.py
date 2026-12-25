"""The committed real-weights parity record backs the figures the changelog and the limitations page quote from it.

- every figure in ``FIGURES`` is printed once at its own place, in the sentences about its own weight set, and equals
  the record's value for that weight set, rounded half-up to the published digits;
- both texts name the record's path;
- the record holds no path from the machine that wrote it.

Pure: reads the committed JSON and Markdown files, imports nothing from MLX or mflux.
"""

import json
import re
from dataclasses import dataclass
from decimal import Decimal
from typing import Any

import pytest

from tests._doc_figures import REPO_ROOT, Near, doc_prints, figures_at, half_up, load_record
from tests.test_committed_artifacts_no_local_paths import local_paths_in

RECORD = "_artifacts/parity/z-image-base_mflux-0.25.0_2026-12-25.json"
QUALITY_TEST = "test_image_quality_ssim_at_default_threshold"

CHANGELOG = "CHANGELOG.md"
LIMITATIONS = "docs/limitations.md"
DOCS = (CHANGELOG, LIMITATIONS)

# The record's name for each run, and the weights repo its sentences name.
ORIGINAL = ("original", "Tongyi-MAI/Z-Image")
Q8_COPY = ("published_q8_copy", "mflux-community/z-image-base-mflux-q8")

# What follows the weights repo in the text, up to the next backtick, so a figure is never read from the other run.
SKIPPED = r"skipped {f} of {n}\b"
STEPS = r"skipped {n} of {f}\b"
SSIM = r"SSIM {f}"


@dataclass(frozen=True, slots=True)
class Case:
    run: tuple[str, str]
    figure: str
    published: str
    digits: int

    @property
    def where(self) -> Near:
        return Near(rf"\(`{re.escape(self.run[1])}`\)[^`]*?{self.figure}")


FIGURES = (
    Case(ORIGINAL, SKIPPED, "13", 0),
    Case(ORIGINAL, STEPS, "50", 0),
    Case(ORIGINAL, SSIM, "0.9901", 4),
    Case(Q8_COPY, SKIPPED, "12", 0),
    Case(Q8_COPY, STEPS, "50", 0),
    Case(Q8_COPY, SSIM, "0.9892", 4),
)


def _doc_text(doc: str) -> str:
    """The limitations page whole; of the changelog only the 0.18.2 section, so another release's figures never
    count."""
    text = (REPO_ROOT / doc).read_text(encoding="utf-8")
    if doc != CHANGELOG:
        return text
    section = re.search(r"^## \[0\.18\.2\].*?(?=^## \[|\Z)", text, flags=re.M | re.S)
    assert section is not None, "CHANGELOG.md has no 0.18.2 section"
    return section.group(0)


def _record_value(record: dict[str, Any], case: Case) -> Decimal:
    name, repo = case.run
    run = record["runs"][name]
    assert run["weights"]["repo"] == repo, f"run {name!r} was made on {run['weights']['repo']}, not on {repo}"
    test = run["tests"][QUALITY_TEST]
    if case.figure == SSIM:
        return Decimal(test["ssim"])
    (handle,) = test["handles"]
    if case.figure == SKIPPED:
        return Decimal(handle["skipped"])
    return Decimal(handle["skipped"] + handle["computed"] + handle["forced"])


@pytest.mark.parametrize("case", FIGURES, ids=lambda c: f"{c.run[0]}-{c.published}")
@pytest.mark.parametrize("doc", DOCS)
def test_published_parity_figure_equals_the_record(doc: str, case: Case) -> None:
    """Bug: a skip count or SSIM of the 0.25.0 run is mistyped in the text, or the record's value changes under it."""
    assert half_up(_record_value(load_record(RECORD), case), case.digits) == case.published
    text = _doc_text(doc)
    assert doc_prints(text, case.where, case.published), (
        f"{doc}: expected {case.published} once at {case.where.pattern!r}, found {figures_at(text, case.where)}"
    )


@pytest.mark.parametrize("doc", DOCS)
def test_the_text_names_the_parity_record(doc: str) -> None:
    """Bug: the figures are quoted without their record, or the record is renamed and the text keeps the old path."""
    assert f"`{RECORD}`" in _doc_text(doc)


SAMPLE = (
    "With the original weights (`Tongyi-MAI/Z-Image`), TeaCache skipped {a} of 50 steps, with SSIM {b}\n"
    "against plain mflux. With the published 8-bit copy (`mflux-community/z-image-base-mflux-q8`), it skipped\n"
    "{c} of 50, with SSIM {d}. Record: `x.json`."
)


def _printed(text: str) -> list[bool]:
    return [doc_prints(text, case.where, case.published) for case in FIGURES]


def test_figures_swapped_between_the_two_weight_sets_are_caught() -> None:
    """Bug: a matcher that accepts a figure anywhere in the paragraph, so the two runs' figures can trade places."""
    assert _printed(SAMPLE.format(a="13", b="0.9901", c="12", d="0.9892")) == [True] * 6
    skips_swapped = _printed(SAMPLE.format(a="12", b="0.9901", c="13", d="0.9892"))
    assert skips_swapped == [False, True, True, False, True, True]
    ssims_swapped = _printed(SAMPLE.format(a="13", b="0.9892", c="12", d="0.9901"))
    assert ssims_swapped == [True, True, False, True, True, False]


def test_the_parity_record_holds_no_home_path() -> None:
    """Bug: the weights folder in the machine's cache (`resolved_snapshot` of the raw run) is copied into the
    record."""
    text = (REPO_ROOT / RECORD).read_text(encoding="utf-8")
    assert local_paths_in(json.loads(text), REPO_ROOT) == []
    assert "resolved_snapshot" not in text
