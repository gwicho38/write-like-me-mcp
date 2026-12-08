"""Regression tests: punctuation rates must describe prose, not code or markup.

The em-dash pattern used to be ``—|--``, so every double hyphen counted as an
em dash: CLI flags (``--depth``), Markdown rules and table separators (``---``,
``|---|``) and YAML front-matter fences. A corpus of technical notes then
reported ~15 em dashes per 1,000 words for an author who rarely uses them, and
``apply_style`` told drafts to "work some in". Semicolons and parentheses in
code had the same problem.

``_punctuation_per_1k(text, 1000)`` returns raw counts, because the rate is
``count / 1000 * 1000``.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_PATH = str(REPO_ROOT / "src")
if SRC_PATH not in sys.path:
    sys.path.insert(0, SRC_PATH)

from write_like_me_mcp import server, style_analyzer  # noqa: E402

#: With a denominator of 1,000 words, a per-1k rate equals the raw count.
ONE_K: int = 1000


def _counts(text: str) -> dict[str, float]:
    return style_analyzer._punctuation_per_1k(text, ONE_K)


@pytest.mark.parametrize(
    "text",
    [
        "Run the tool with git log --depth 3 to see it.",
        "Use --no-verify only when the hook is broken.",
        "First part\n\n---\n\nSecond part",
        "| Name | Value |\n|---|---|\n| a | b |",
        "---\ntitle: Notes\ndate: 2024-01-01\n---\n\nBody text here.",
        "A long rule\n\n----------\n\nmore text",
    ],
    ids=["cli-flag-mid", "cli-flag-start", "md-rule", "md-table", "front-matter", "long-rule"],
)
def test_double_hyphens_that_are_not_dashes_count_zero(text: str) -> None:
    assert _counts(text)["em_dash"] == 0.0


@pytest.mark.parametrize(
    "text",
    [
        "Before\n\n```bash\nfoo -- bar; baz (qux) — x\n```\n\nAfter",
        "Before\n\n~~~\nfoo -- bar; baz (qux) — x\n~~~\n\nAfter",
        "Call `foo -- bar; baz (qux) — x` to run it",
        "Call ``a -- b; c (d)`` to run it",
    ],
    ids=["backtick-fence", "tilde-fence", "inline-code", "double-backtick-inline"],
)
def test_code_is_not_counted_as_prose_punctuation(text: str) -> None:
    counts = _counts(text)
    assert counts["em_dash"] == 0.0
    assert counts["semicolon"] == 0.0
    assert counts["parentheses"] == 0.0


def test_unclosed_fence_runs_to_end_of_document() -> None:
    assert _counts("Prose here\n\n```\ncode -- here; (x)\nmore code;")["semicolon"] == 0.0


@pytest.mark.parametrize(
    "text",
    ["word—word", "word — word", "word -- word", "word--word"],
    ids=["closed-em", "spaced-em", "spaced-double-hyphen", "closed-double-hyphen"],
)
def test_real_dashes_count_one(text: str) -> None:
    assert _counts(text)["em_dash"] == 1.0


def test_prose_punctuation_outside_code_still_counts() -> None:
    text = "One; two (three) — four.\n\n```\nx; (y) -- z\n```\n\nFive; six."
    counts = _counts(text)
    assert counts["semicolon"] == 2.0
    assert counts["parentheses"] == 2.0
    assert counts["em_dash"] == 1.0


def test_profile_rate_uses_prose_words_only() -> None:
    """Code words do not dilute the denominator of a punctuation rate."""
    prose = " ".join(["word"] * 999) + "; end"
    code = "\n\n```\n" + " ".join(["token"] * 1000) + "\n```\n"
    profile = style_analyzer.analyze_text(prose + code, profile_name="t")
    assert profile.punctuation_per_1k["semicolon"] == 1.0


def test_style_guide_tells_writer_not_to_add_em_dashes_when_rare() -> None:
    body = " ".join(["word"] * 2000) + " — end."
    guide = style_analyzer.analyze_text(body, profile_name="t").style_guide_md
    assert "Do not add em dashes" in guide
    assert "—" not in guide


def test_style_guide_allows_em_dashes_when_frequent() -> None:
    sentence = "We ship code — every day. "
    guide = style_analyzer.analyze_text(sentence * 200, profile_name="t").style_guide_md
    assert "Em dashes are part of the author's punctuation" in guide


def _profile(text: str) -> style_analyzer.StyleProfile:
    return style_analyzer.analyze_text(text, profile_name="t")


def test_apply_style_does_not_ask_for_em_dashes_at_a_low_rate() -> None:
    author = _profile(" ".join(["word"] * 999) + " — end.")  # ~1 per 1k
    draft = _profile("We ship code every day. Tests keep us honest.")
    joined = " ".join(server._draft_observations(draft, author)).lower()
    assert "work some in" not in joined
    assert "em dash" not in joined


def test_apply_style_tells_draft_to_cut_em_dashes_the_author_rarely_uses() -> None:
    author = _profile(" ".join(["word"] * 3000) + ".")
    draft = _profile("We ship code — every day. Tests — always — keep us honest.")
    joined = " ".join(server._draft_observations(draft, author)).lower()
    assert "em dash" in joined
    assert "cut" in joined or "remove" in joined


def test_apply_style_observations_contain_no_em_dashes() -> None:
    """The guidance text itself must not model em-dash use."""
    author = _profile("We ship code — every day. " * 200)
    draft = _profile(
        "Notwithstanding the aforementioned considerations, the evaluation was "
        "undertaken by the committee in order that a determination was reached."
    )
    for line in server._draft_observations(draft, author):
        assert "—" not in line


def test_unclosed_fence_in_one_document_does_not_swallow_the_next() -> None:
    """Code is stripped per document, so a stray fence stays in its own file.

    On the joined corpus an unclosed fence in one ``.txt`` file ran to the end
    of the whole corpus, dropping every later document from the denominator.
    """
    broken = "Notes on a lab.\n\n```\nint x = 1;\n"
    prose = " ".join(["word"] * 999) + "; end."
    profile = style_analyzer.analyze_documents([broken, prose], profile_name="t")
    # 4 prose words in the first document + 1,000 in the second.
    assert profile.punctuation_per_1k["semicolon"] == round(1 / 1004 * 1000, 4)
