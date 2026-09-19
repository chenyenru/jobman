"""Browser acceptance checks. Reads live data; all writes/probes are intercepted.

Run with an isolated Playwright Python and --url pointing at a board preview.
Screenshots contain actual controller observations; interaction fixtures are
never persisted to the controller or included in screenshots.
"""
import argparse
import copy
import json
import re
from pathlib import Path
import time
from urllib.parse import quote, urlparse, parse_qs

from playwright.sync_api import sync_playwright, expect


def verify(url, output, source_ui=False):
    output.mkdir(parents=True, exist_ok=True)
    (output / 'browser-checks.json').write_text(json.dumps({'passed': False, 'status': 'running', 'url': url, 'started_at': time.time()}, indent=2))
    checks = []
    unexpected_writes = []
    dashboard = None
    if source_ui:
        import runpy
        dashboard = runpy.run_path(str(Path(__file__).parents[1] / 'jobman' / 'board_ui.py'))['DASHBOARD']
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={'width': 1440, 'height': 1080})
        errors = []
        page.on('pageerror', lambda error: errors.append(str(error)))
        def guard(route):
            if route.request.method != 'GET':
                unexpected_writes.append(route.request.method + ' ' + route.request.url)
                route.abort()
            else:
                route.continue_()
        def attach_guards(target):
            # Every browser page rejects writes before they can reach the controller.
            target.route('**/api/**', guard)
            if dashboard:
                target.route(re.compile(re.escape(url) + r'/(?:\?.*)?$'),
                             lambda route: route.fulfill(body=dashboard, content_type='text/html'))
        attach_guards(page)
        page.goto(url, wait_until='networkidle')
        expect(page.locator('.task-card').first).to_be_visible(timeout=20000)
        assert page.title() == 'Calibarn · TPU Control'
        assert page.evaluate('document.documentElement.scrollWidth <= innerWidth')
        snapshot = page.request.get(url + '/api/snapshot').json()
        assert sum(e.get('activity',{}).get('state')!='COMPLETED' for e in snapshot['experiments']) == page.locator('.task-card').count()
        page.screenshot(path=str(output / 'experiments-desktop.png'), full_page=True)
        page.screenshot(path=str(output / 'dashboard-preview.png'))
        page.get_by_role('button', name='TPU fleet', exact=True).click()
        expect(page.locator('#infrastructure')).to_be_visible()
        expect(page.locator('#experiments')).not_to_be_visible()
        page.get_by_label('Filter', exact=True).fill('no-such-tpu-verification')
        expect(page.get_by_text('No matching items.', exact=True)).to_be_visible()
        page.get_by_label('Filter', exact=True).fill('')
        page.get_by_role('tab', name='Resources', exact=True).focus()
        page.keyboard.press('ArrowRight')
        expect(page.get_by_role('tab', name='Attention', exact=True)).to_be_focused()
        page.get_by_role('tab', name='Resources', exact=True).click()
        page.screenshot(path=str(output / 'fleet-desktop.png'), full_page=True)
        checks.append('Navigation, URL state, fleet search, keyboard tabs and viewport fit')
        candidates = [r for r in snapshot['resources'] if r.get('external_run_id')]
        candidates = candidates[:6] or snapshot['resources'][:1]
        resource, actual_inspection = candidates[0], None
        for candidate in candidates:
            response = page.request.get(url + '/api/resources/' + quote(candidate['resource_id'], safe='') + '/inspect', timeout=25000)
            assert response.ok, response.text()
            data = response.json()
            assert data['resource']['resource_id'] == candidate['resource_id']
            assert all('claim_token' not in run and 'detail' not in run for run in data.get('runs', []))
            if actual_inspection is None or any(log.get('available') for log in data.get('logs', [])):
                resource, actual_inspection = candidate, data
            if any(log.get('available') for log in data.get('logs', [])):
                break
        page.evaluate('(id) => openInspector(id)', resource['resource_id'])
        expect(page.locator('#inspector')).to_be_visible()
        expect(page.locator('#inspector-body').get_by_role('heading', name='Logs', exact=True)).to_be_visible(timeout=25000)
        assert parse_qs(urlparse(page.url).query)['resource'] == [resource['resource_id']]
        page.locator('#inspection-follow').uncheck()
        expect(page.locator('#inspector-refresh')).to_be_enabled(timeout=15000)
        page.screenshot(path=str(output / 'inspection-desktop.png'), full_page=True)
        if page.locator('.log-view').count():
            page.locator('.log-view').first.scroll_into_view_if_needed()
            page.screenshot(path=str(output / 'inspection-logs-desktop.png'))
        # A copied resource URL must open the same drawer after a full reload.
        page.reload(wait_until='networkidle')
        expect(page.locator('#inspector')).to_be_visible(timeout=25000)
        expect(page.locator('#inspector-title')).to_have_text(resource['tpu_name'], timeout=25000)
        expect(page.locator('#inspector-body').get_by_role('heading', name='Logs', exact=True)).to_be_visible(timeout=25000)
        page.keyboard.press('Escape')
        expect(page.locator('#inspector')).not_to_be_visible()
        page.wait_for_function("!new URLSearchParams(location.search).has('resource')", timeout=5000)
        assert 'resource' not in parse_qs(urlparse(page.url).query)
        checks.append('Actual inspection API, captured logs, resource deep-link reload and Escape URL cleanup')
        page.get_by_role('button', name='Observation health', exact=True).click()
        expect(page.get_by_role('heading', name='Worker and device observations', exact=True)).to_be_visible()
        page.screenshot(path=str(output / 'health-desktop.png'), full_page=True)
        page.get_by_role('button', name='Assignments', exact=True).click()
        expect(page.locator('#assignment-table')).to_be_visible()
        page.screenshot(path=str(output / 'assignments-desktop.png'), full_page=True)
        checks.append('Health explanations and assignment workflow visible')

        fixture = copy.deepcopy(snapshot)
        now = time.time()
        r = copy.deepcopy(resource)
        r.update(resource_id='browser-fixture-slot', tpu_name='browser-fixture-tpu', region='us-east5', zone='us-east5-b', accelerator='v6e-8', jobman_state='BUSY', cloud_state='READY', cloud_observed_at=now, cloud_freshness='fresh', cloud_error=None, verified_idle=True, assigned_experiment_id=None)
        r['reservation'] = {'kind':'CAPACITY_HOLD','label':'Capacity hold','confirmed':True}
        r['availability'] = {'state':'IDLE','label':'Idle · reserved','reason':'All workers and devices verified idle.','observed_at':now,'freshness':'fresh','can_assign':True}
        fixture['resources'] = [r]
        exp = copy.deepcopy(fixture['experiments'][0])
        exp.update(experiment_id='browser-fixture-exp', title='Browser fixture experiment', lifecycle='ACTIVE', task_kind='inference', assigned_resources=[r], shard_details=[])
        exp['activity'] = {'state':'PROGRESSING','label':'Progressing','reason':'Counter increased','observed_at':now}
        exp['progress'] = {'completed':42,'total':100,'observed_at':now,'freshness':'fresh'}
        fixture['experiments']=[exp]
        assignment = {'csrf_token':'browser-fixture-only','experiments':[{'experiment_id':exp['experiment_id'],'title':exp['title'],'lifecycle':'ACTIVE','compatible_accelerators':['v6e-8'],'allowed_regions':['us-east5']}],'requests':[]}
        posts = []
        inspection_gets = []
        defer_verification = False
        deferred_routes = []
        inspection = {'resource': r, 'generated_at': now, 'runs': [], 'freshness': [],
                      'wandb_urls': ['https://wandb.ai/browser/fixture/runs/check1'], 'limitations': [],
                      'logs': [{'id': 'fixture-log', 'label': 'Worker 0 fixture', 'source': 'mocked observation',
                                'worker': 0, 'available': True, 'observed_at': now, 'truncated': True,
                                'text': 'optimizer_step=7\nloss=0.32\nruntime ready'}]}
        verification_result = {**inspection, 'verification': {'workers_observed': 0,
                               'error': 'Mock verification: worker permission check unavailable'}}
        inspect_path = 'resources/' + quote(r['resource_id'], safe='') + '/inspect'
        verify_path = 'resources/' + quote(r['resource_id'], safe='') + '/refresh'
        def fixture_route(route):
            path = route.request.url.split('/api/', 1)[-1]
            if route.request.method == 'GET':
                if path == 'snapshot': route.fulfill(json=fixture)
                elif path == 'assignments': route.fulfill(json=assignment)
                elif path == inspect_path:
                    inspection_gets.append(path)
                    route.fulfill(json=inspection)
                else: route.abort()
            elif path == 'assignments/preview':
                posts.append(path)
                body=route.request.post_data_json
                assert body['assignments']==[{'resource_id':r['resource_id'],'experiment_id':exp['experiment_id']}]
                route.fulfill(json={'preview_token':'test-only','expires_at':time.time()+120,'can_apply':True,'rows':[{'resource_id':r['resource_id'],'experiment_id':exp['experiment_id'],'blocked_reasons':[],'warnings':['Recheck all workers before applying']}]})
            elif path == 'assignments/apply':
                posts.append(path)
                route.fulfill(json={'request':{'request_id':'browser-fixture-request','status':'PENDING','assignments':[{'resource_id':r['resource_id'],'experiment_id':exp['experiment_id']}]}})
            elif path == verify_path and route.request.method == 'POST':
                posts.append(path)
                assert route.request.post_data_json == {}
                assert route.request.headers.get('x-csrf-token') == assignment['csrf_token']
                if defer_verification:
                    deferred_routes.append(route)
                else:
                    route.fulfill(json=verification_result)
            else:
                unexpected_writes.append(route.request.method + ' ' + route.request.url)
                route.abort()
        page.route('**/api/**', fixture_route)
        page.evaluate('async()=>{while(pending)await new Promise(r=>setTimeout(r,30));await refresh()}')
        page.locator('#assignment-scope').select_option('idle')
        page.get_by_label('Select browser-fixture-slot', exact=True).check()
        page.locator('#assignment-bulk').select_option(exp['experiment_id'])
        page.get_by_role('button',name='Set selected',exact=True).click()
        page.locator('.assignment-select').focus()
        page.evaluate('refresh()')
        expect(page.locator('.assignment-select')).to_be_focused()
        expect(page.locator('.assignment-select')).to_have_value(exp['experiment_id'])
        page.get_by_role('button',name='Preview assignments',exact=True).click()
        expect(page.locator('#assignment-preview')).to_be_visible()
        assert posts == ['assignments/preview']
        page.get_by_role('button',name='Confirm and queue assignments',exact=True).click()
        expect(page.locator('#assignment-message')).to_contain_text('Not yet running')
        assert posts == ['assignments/preview','assignments/apply']
        checks.append('Idle capacity reservation can be drafted; refresh preserves selection; preview and explicit confirmation required (mock POSTs only)')
        page.evaluate('(id) => openInspector(id)', r['resource_id'])
        expect(page.locator('.log-view')).to_have_text(inspection['logs'][0]['text'], timeout=15000)
        assert posts.count(verify_path) == 0
        before_follow = len(inspection_gets)
        page.evaluate('document.activeElement?.blur()')
        with page.expect_response(lambda response: response.url.endswith('/' + inspect_path)):
            page.evaluate('async()=>{while(pending)await new Promise(r=>setTimeout(r,30));await refresh()}')
        assert len(inspection_gets) > before_follow
        assert posts.count(verify_path) == 0
        page.locator('#inspection-follow').uncheck()
        before_pause = len(inspection_gets)
        page.evaluate('async()=>{while(pending)await new Promise(r=>setTimeout(r,30));await refresh()}')
        assert len(inspection_gets) == before_pause
        log_search = page.get_by_role('searchbox', name='Search Worker 0 fixture', exact=True)
        log_search.fill('OPTIMIZER')
        expect(page.locator('.log-view')).to_have_text('optimizer_step=7')
        log_search.fill('not-a-captured-line')
        expect(page.locator('.log-view')).to_have_text('No matching captured lines.')
        log_search.fill('loss')
        page.locator('#inspection-follow').check()
        log_search.focus()
        before_focused = len(inspection_gets)
        page.evaluate('async()=>{while(pending)await new Promise(r=>setTimeout(r,30));await refresh()}')
        assert len(inspection_gets) == before_focused
        expect(log_search).to_have_value('loss')
        expect(page.locator('.log-view')).to_have_text('loss=0.32')
        page.locator('#inspection-follow').uncheck()
        page.get_by_role('button', name='Verify TPU now', exact=True).click()
        expect(page.locator('#inspector-verification')).to_contain_text('worker permission check unavailable', timeout=15000)
        page.wait_for_function('!verificationBusy')
        assert posts.count(verify_path) == 1
        assert len([path for path in posts if path.endswith('/refresh')]) == 1
        checks.append('Follow reads only GETs; pause and focused log filter retain text; explicit Verify sends one intercepted POST and displays verification.error')
        # Hold the second mock response until the drawer has been closed.
        defer_verification = True
        page.get_by_role('button', name='Verify TPU now', exact=True).click()
        page.wait_for_function('verificationBusy')
        page.get_by_role('button', name='Close TPU inspection', exact=True).click()
        expect(page.locator('#inspector')).not_to_be_visible()
        assert deferred_routes, 'Second explicit verification did not reach the intercepted route'
        deferred_routes.pop().fulfill(json=verification_result)
        page.wait_for_function('!verificationBusy')
        expect(page.locator('#inspector')).not_to_be_visible()
        page.wait_for_function("!new URLSearchParams(location.search).has('resource')", timeout=5000)
        assert 'resource' not in parse_qs(urlparse(page.url).query)
        assert posts.count(verify_path) == 2
        checks.append('Closing a pending mocked verification keeps the drawer closed and clears the resource URL')
        page.get_by_role('button',name='Experiments',exact=True).click()
        exp['title']='<img src=x onerror="window.injected=true">'
        exp['activity']['observed_at']=time.time()+600
        r['availability']['observed_at']=time.time()-600
        page.evaluate('async()=>{while(pending)await new Promise(r=>setTimeout(r,30));await refresh()}')
        expect(page.locator('.task-title')).to_have_text(exp['title'])
        assert page.locator('.task-card img').count()==0
        assert page.evaluate('window.injected') is None
        assert page.locator('.task-card .badge.progressing').count()==0
        assert page.locator('.metric').filter(has_text='Verified idle devices').locator('.metric-value').inner_text()=='0'
        checks.append('Remote text cannot execute markup; future activity and expired idle evidence downgraded')
        page.route('**/api/snapshot',lambda route:route.abort())
        page.evaluate('async()=>{while(pending)await new Promise(r=>setTimeout(r,30));await refresh()}')
        expect(page.locator('body')).to_have_class('disconnected')
        expect(page.locator('#banner')).to_be_visible()
        assert page.locator('.badge.progressing,.badge.active').count()==0
        checks.append('Disconnected board removes current activity confidence')
        mobile=browser.new_page(viewport={'width':390,'height':844})
        mobile.on('pageerror',lambda error:errors.append(str(error)))
        attach_guards(mobile)
        mobile.goto(url,wait_until='networkidle')
        expect(mobile.locator('.task-card').first).to_be_visible(timeout=20000)
        assert mobile.evaluate('document.documentElement.scrollWidth <= innerWidth')
        mobile.screenshot(path=str(output/'experiments-mobile.png'),full_page=True)
        for view in ['TPU fleet','Assignments','Observation health']:
            mobile.get_by_role('button',name=view,exact=True).click()
            assert mobile.evaluate('document.documentElement.scrollWidth <= innerWidth'),view
        checks.append('390px mobile navigation and all views fit without page overflow')
        assert not unexpected_writes, unexpected_writes
        assert not errors,errors
        browser.close()
    report={'passed':True,'url':url,'source_ui':source_ui,'verified_at':time.time(),'checks':checks,'browser_errors':errors,'actual_experiments':len(snapshot['experiments']),'actual_resources':len(snapshot['resources']),
            'actual_inspection_log_tails':sum(bool(log.get('available')) for log in actual_inspection.get('logs', [])),
            'mocked_verification_posts':posts.count(verify_path), 'unexpected_live_writes':unexpected_writes}
    (output/'browser-checks.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--url',default='http://127.0.0.1:8790')
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--source-ui',action='store_true',help='Use current source HTML against preview APIs during development')
    args=parser.parse_args()
    try:
        verify(args.url.rstrip('/'),args.output,args.source_ui)
    except Exception as error:
        args.output.mkdir(parents=True, exist_ok=True)
        (args.output / 'browser-checks.json').write_text(json.dumps({'passed': False, 'status': 'failed', 'error_type': type(error).__name__, 'error': str(error)}, indent=2))
        raise
