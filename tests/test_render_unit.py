from app.main import _rendered_markdown
from app.pipeline import ExtractResponse, ExtractedPage


def page(
    requested_url: str,
    *,
    final_url: str | None = None,
    title: str | None = None,
    markdown: str = "body",
) -> ExtractedPage:
    return ExtractedPage(
        requested_url=requested_url,
        final_url=final_url,
        title=title,
        extraction_state="extracted" if markdown else "empty",
        markdown=markdown,
    )


def render(*pages: ExtractedPage) -> str:
    return _rendered_markdown(
        ExtractResponse(request_id="r", outcome="completed", pages=list(pages))
    )


def test_each_page_gets_a_title_and_url_header() -> None:
    assert render(
        page("https://a.test/1", final_url="https://a.test/final", title="First"),
        page("https://b.test/2", title="Second"),
    ) == (
        "## First\nhttps://a.test/final\n\nbody\n\n"
        "## Second\nhttps://b.test/2\n\nbody"
    )


def test_empty_pages_contribute_nothing() -> None:
    assert render(page("https://a.test/1", title="Empty", markdown="")) == ""


def test_missing_title_falls_back_to_the_final_url() -> None:
    assert render(page("https://a.test/1", final_url="https://a.test/final")) == (
        "## https://a.test/final\nhttps://a.test/final\n\nbody"
    )


def test_missing_final_url_falls_back_to_the_requested_url() -> None:
    assert render(page("https://a.test/1")) == (
        "## https://a.test/1\nhttps://a.test/1\n\nbody"
    )


def test_a_multiline_title_is_collapsed() -> None:
    rendered = render(page("https://a.test/1", title="  First\n\n  line  "))

    assert rendered.startswith("## First line\nhttps://a.test/1")
