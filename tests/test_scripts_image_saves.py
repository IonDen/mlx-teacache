"""Every image that a script saves through mflux replaces the file of that name.

mflux's ``GeneratedImage.save`` writes ``vanilla_1.png`` beside an existing ``vanilla.png`` unless it is told
``overwrite=True``. A second run then leaves the old picture under the name that the comparison reads.

Pillow's ``Image.save`` replaces the file by itself and takes no such argument, so its call sites are listed here:
a new ``.save(...)`` in ``scripts/`` either says ``overwrite=True`` or is added to the list by hand."""

import ast
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"

# (script, what .save is called on)
PILLOW_SAVES = {
    ("_comparison_sheet.py", "img.convert('RGB')"),
    ("bench_comparison.py", "build_contact_sheet(frame_paths(frames_dir_for(RAW_ROOT, slug, cond)), kinds)"),
    ("bench_klein_base_vs_distilled.py", "img"),
    ("generate_init_image_fixtures.py", "generate_natural()"),
    ("generate_init_image_fixtures.py", "generate_synthetic()"),
    ("validate_klein_base_9b.py", "image.image"),
}
MFLUX_SAVES = {"save", "save_with_image", "save_with_heatmap", "save_concept_heatmap"}


def _saves_that_may_keep_an_old_file(name: str, source: str) -> list[str]:
    """``file:line`` of every save that neither says ``overwrite=True`` nor is a listed Pillow save."""
    return [
        f"{name}:{node.lineno}"
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr in MFLUX_SAVES
        and (name, ast.unparse(node.func.value)) not in PILLOW_SAVES
        and not any(
            keyword.arg == "overwrite" and ast.unparse(keyword.value) == "True" for keyword in node.keywords
        )
    ]


def test_the_scan_finds_a_save_without_overwrite() -> None:
    """Bug: the scan matches nothing, or takes ``overwrite=False`` or a Pillow-like name for an answer."""
    source = (
        "image.save(path=str(p), export_json_metadata=False)\n"
        "image.save(path=p, overwrite=False)\n"
        "result.save_with_heatmap(p)\n"
        "img.save(p)\n"
        "image.save(path=p, overwrite=True)\n"
    )
    assert _saves_that_may_keep_an_old_file("new.py", source) == [
        "new.py:1",
        "new.py:2",
        "new.py:3",
        "new.py:4",
    ]


def test_every_image_a_script_saves_replaces_the_old_one() -> None:
    """Bug: a script saves without ``overwrite=True``, so a repeated run measures or shows the picture of the first."""
    scripts = sorted(SCRIPTS.glob("*.py"))
    found = [
        line for path in scripts for line in _saves_that_may_keep_an_old_file(path.name, path.read_text())
    ]
    assert found == []
