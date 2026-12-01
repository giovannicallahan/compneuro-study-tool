"""The Beginner/Advanced switch must visibly change the page."""
from models.generic_callbacks import deeper_state
from models.generic_layout import render_model_page


def _ids(node, found):
    if isinstance(node, (list, tuple)):
        for n in node:
            _ids(n, found)
        return found
    if getattr(node, "id", None):
        found.add(node.id)
    _ids(getattr(node, "children", None) or [], found)
    return found


def test_beginner_hides_go_deeper():
    style, is_open, note = deeper_state("beginner", "sdt_2afc")
    assert style == {"display": "none"} and is_open is False and note == []


def test_advanced_opens_go_deeper_and_says_so():
    style, is_open, note = deeper_state("advanced", "sdt_2afc")
    assert style == {"display": "block"} and is_open is True
    assert note[1].href == "#model-deeper-sdt_2afc"


def test_page_has_the_note_and_the_section():
    ids = _ids(render_model_page("sdt_2afc"), set())
    assert {"model-level-toggle", "model-level-note-sdt_2afc", "model-deeper-sdt_2afc"} <= ids
