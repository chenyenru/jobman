"""Exercise completion in a temporary board. Never connects to live state/TPUs."""
import json
from http.server import ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
from urllib.request import Request, urlopen

from playwright.sync_api import sync_playwright, expect
from jobman.board_server import make_handler
from tests.test_board import make_database, registry


def verify():
    with TemporaryDirectory(prefix='board-completion-test-') as directory:
        db = make_database(Path(directory))
        config = registry()
        config.experiments[0].title = 'Completion test'
        config.experiments[0].assigned_resource_ids = ['q:0']
        server = ThreadingHTTPServer(('127.0.0.1', 0), make_handler(db, config))
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        base = f'http://127.0.0.1:{server.server_port}'
        try:
            with sync_playwright() as p:
                browser = p.chromium.launch()
                page = browser.new_page(viewport={'width': 1440, 'height': 1000})
                errors, writes = [], []
                page.on('pageerror', lambda error: errors.append(str(error)))
                page.on('request', lambda request: writes.append(request.url) if request.method == 'POST' else None)
                page.goto(base)
                complete = page.get_by_role('button', name='Mark Completion test complete', exact=True)
                expect(complete).to_be_enabled()
                complete.click()
                dialog = page.get_by_role('dialog', name='Mark experiment complete?')
                expect(dialog).to_be_visible()
                expect(dialog).to_contain_text('running capacity holders')
                page.get_by_role('button', name='Cancel', exact=True).click()
                expect(dialog).not_to_be_visible()
                assert not writes and not db.experiment_states()
                complete.click()
                # Failed server response must keep the dialog open and expose
                # the error without changing either local or durable lifecycle.
                page.route('**/api/experiments/experiment/complete', lambda route: route.fulfill(
                    status=503, content_type='application/json', body=json.dumps({'error':'Temporary completion test failure'})))
                page.get_by_role('button', name='Mark complete and reassign TPUs').click()
                expect(page.get_by_role('alert')).to_contain_text('Temporary completion test failure')
                expect(dialog).to_be_visible()
                assert not db.experiment_states()
                page.unroute('**/api/experiments/experiment/complete')
                page.get_by_role('button', name='Mark complete and reassign TPUs').click()
                expect(dialog).not_to_be_visible()
                expect(page.locator('#completion-message')).to_contain_text('Idle held TPUs will be reassigned')
                expect(complete).to_have_count(0)
                assert db.experiment_states()['experiment']['lifecycle'] == 'COMPLETED'
                timestamp = db.experiment_states()['experiment']['completed_at']
                page.locator('#experiment-status').select_option('completed')
                expect(page.locator('.task-card')).to_have_count(1)
                expect(page.locator('.task-card')).to_contain_text('1 TPU allocation pending reassignment')
                assert len(writes) == 2 and all(url.endswith('/experiment/complete') for url in writes)
                page.reload()
                expect(page.locator('#connection-label')).to_have_text('View connected')
                page.locator('#experiment-status').select_option('completed')
                expect(page.locator('.task-card')).to_have_count(1)
                assert db.experiment_states()['experiment']['completed_at'] == timestamp
                for width in [1440, 390]:
                    page.set_viewport_size({'width':width,'height':1000})
                    assert page.evaluate('document.documentElement.scrollWidth <= innerWidth'), page.evaluate('({width:innerWidth,scroll:document.documentElement.scrollWidth,nodes:[...document.querySelectorAll("body *")].filter(e=>e.getBoundingClientRect().right>innerWidth).map(e=>({tag:e.tagName,id:e.id,cls:e.className,right:e.getBoundingClientRect().right})).slice(0,12)})')
                assert not errors, errors
                browser.close()
            print(json.dumps({'passed':True,'checks':['cancel','HTTP failure','completion','pending release feedback',
                'completed filter','durable reload','mobile layout','no JavaScript errors'],'state':'temporary only'}))
        finally:
            server.shutdown(); server.server_close(); thread.join()


if __name__ == '__main__':
    verify()
