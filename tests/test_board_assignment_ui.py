from html.parser import HTMLParser

from jobman.board_ui import DASHBOARD


class Elements(HTMLParser):
    def __init__(self):
        super().__init__()
        self.ids = {}

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if 'id' in attrs:
            assert attrs['id'] not in self.ids
            self.ids[attrs['id']] = (tag, attrs)


def test_assignment_controls_and_safe_confirmation_present():
    page = Elements()
    page.feed(DASHBOARD)
    for name in ('assignment-bulk', 'assignment-scope'):
        assert page.ids[name][0] == 'select'
    for name in ('assignment-set', 'assignment-review', 'assignment-apply',
                 'assignment-clear', 'assignment-cancel'):
        assert page.ids[name][1]['type'] == 'button'
    assert 'hidden' in page.ids['assignment-preview'][1]
    assert 'Select all filtered resources' in DASHBOARD
    assert 'X-CSRF-Token' in DASHBOARD
    assert 'innerHTML' not in DASHBOARD
    assert 'Confirm and queue assignments' in DASHBOARD
    assert 'Draft changed during preview' in DASHBOARD
    assert 'assignmentSelected=new Set()' in DASHBOARD
    assert 'assignmentDraft=new Map()' in DASHBOARD
    assert 'dragstart' not in DASHBOARD
