"""외부 연결·제출 없이 실제 통신 예외와 운영 재시작 경계를 검사한다."""
import contextlib
import datetime as dt
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import official_runner as runner
import supervise_official as supervisor


class NetworkFailureReproduction(unittest.TestCase):
    def test_transport_failure_stops_original_runner_with_exit_78(self):
        httpx = runner.preserved.httpx
        calls = []

        def disconnect(request):
            calls.append(request.method)
            raise httpx.ConnectError('테스트 통신 단절', request=request)

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            private, state = root/'private', root/'state'
            private.mkdir(); state.mkdir()
            with runner.OriginalSession(
                profile=runner.load_profile(runner.ROOT/'agent/profile99-production.json'),
                token='test-only', credentials=root/'credentials.json',
                checkpoint=root/'client.json', retry_delay=0,
                transport=httpx.MockTransport(disconnect),
            ) as session:
                def fail(*args):
                    session._api('GET', '/api/my_profile/')
                with patch.object(runner, 'PRIVATE', private), patch.object(runner, 'STATE', state), \
                        patch.object(runner, 'load_private_input', return_value=({}, None)), \
                        patch.object(runner, 'run', side_effect=fail), \
                        patch('sys.argv', ['official_runner.py', '--mode', 'production']), \
                        contextlib.redirect_stdout(io.StringIO()):
                    result = runner.main()
            self.assertEqual(result, 78)
            self.assertEqual(calls, ['GET']*3)
            status = json.loads((state/'status.json').read_text())
            self.assertEqual(status['status'], '운영 확인 필요')
            self.assertEqual(status['reason'], 'Network request failed; resume this checkpoint or submission ID.')
            self.assertFalse(status['uploads_enabled'])


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        (self.root/'state').mkdir()
        self.client = self.root/'private/official/production/client_checkpoint.json'
        self.client.parent.mkdir(parents=True)
        self.client.write_text(json.dumps({'operations': {'decision:official:old-round': {
            'state': 'finished', 'result': {'validation_status': 'VALID'}}}}))
        self.started = dt.datetime.now(dt.timezone.utc)

    def status(self, **changes):
        value = {'status': '운영 확인 필요', 'reason': supervisor.NETWORK_FAILURE,
                 'uploads_enabled': False, 'checked_at_utc': dt.datetime.now(dt.timezone.utc).isoformat()}
        value.update(changes)
        (self.root/'state/status.json').write_text(json.dumps(value))

    def test_only_current_transport_failure_with_finished_operations_retries(self):
        self.status()
        self.assertTrue(supervisor.retry_allowed(self.root, 'production', 78, self.started))
        for code in (0, 1, -15):
            self.assertFalse(supervisor.retry_allowed(self.root, 'production', code, self.started))
        self.status(checked_at_utc=(self.started-dt.timedelta(seconds=1)).isoformat())
        self.assertFalse(supervisor.retry_allowed(self.root, 'production', 78, self.started))

    def test_pending_or_unknown_submissions_never_retry(self):
        self.status()
        for state in ('new', 'allocating', 'allocated', 'stored', 'completed', 'creating', 'submitted', None):
            with self.subTest(state=state):
                self.client.write_text(json.dumps({'operations': {'original': {'state': state}}}))
                self.assertFalse(supervisor.retry_allowed(self.root, 'production', 78, self.started))

    def test_auth_quota_configuration_and_ambiguous_errors_stop(self):
        for reason in ('HTTP 401; inspect the existing submission or organizer status.',
                       '무료 Basic 데이터 계정 확인 실패: 수집 중지',
                       '운영 코드 또는 후보의 준비 검증이 일치하지 않습니다.',
                       supervisor.NETWORK_FAILURE+' unexpected'):
            self.status(reason=reason)
            self.assertFalse(supervisor.retry_allowed(self.root, 'production', 78, self.started))
        self.status(status='제출 결과 불명확: 원본 checkpoint 보존, 수동 복구 확인 필요')
        self.assertFalse(supervisor.retry_allowed(self.root, 'production', 78, self.started))

    def test_missing_malformed_or_incomplete_evidence_stops(self):
        self.status()
        for content in ('invalid', '{}', '[]', '{"operations": null}', '{"operations": [1]}'):
            self.client.write_text(content)
            self.assertFalse(supervisor.retry_allowed(self.root, 'production', 78, self.started))
        self.client.unlink()
        self.assertFalse(supervisor.retry_allowed(self.root, 'production', 78, self.started))

    def test_long_outage_has_capped_delays_and_recovers_without_checkpoint_changes(self):
        original = self.client.read_bytes()
        sleeps, calls = [], []
        def child(command):
            calls.append(command)
            if len(calls) <= 6:
                self.status()
                return 78
            return 0
        with contextlib.redirect_stdout(io.StringIO()):
            result = supervisor.supervise(self.root, 'production', run_child=child, sleep=sleeps.append)
        self.assertEqual(result, 0)
        self.assertEqual(sleeps, [60, 120, 240, 300, 300, 300])
        self.assertEqual(len(calls), 7)
        self.assertTrue(all(cmd[-2:] == ['--mode', 'production'] for cmd in calls))
        self.assertEqual(original, self.client.read_bytes())

    def test_check_only_once_and_prepare_now_do_not_schedule_retries(self):
        for flag in ('once', 'check_only', 'prepare_now'):
            sleeps = []
            def child(command):
                self.status()
                return 78
            with contextlib.redirect_stdout(io.StringIO()):
                code = supervisor.supervise(self.root, 'production', **{flag: True},
                                            run_child=child, sleep=sleeps.append)
            self.assertEqual(code, 78)
            self.assertEqual(sleeps, [])

    def test_real_transport_failure_through_original_main_then_supervisor_recovers(self):
        httpx = runner.preserved.httpx
        requests, sleeps, children = [], [], []
        original = self.client.read_bytes()
        def transport(request):
            requests.append(request.method)
            if len(requests) <= 3:
                raise httpx.ConnectError('테스트 통신 단절', request=request)
            return httpx.Response(200, json={'status': '통과'})
        with runner.OriginalSession(
            profile=runner.load_profile(runner.ROOT/'agent/profile99-production.json'),
            token='test-only', credentials=self.root/'credentials.json',
            checkpoint=self.root/'transport.json', retry_delay=0,
            transport=httpx.MockTransport(transport),
        ) as session:
            def run(*args):
                session._api('GET', '/api/my_profile/')
            def child(command):
                children.append(command)
                with patch('sys.argv', command[2:]):
                    return runner.main()
            with patch.object(runner, 'PRIVATE', self.root/'private'), \
                    patch.object(runner, 'STATE', self.root/'state'), \
                    patch.object(runner, 'load_private_input', return_value=({}, None)), \
                    patch.object(runner, 'run', side_effect=run), \
                    contextlib.redirect_stdout(io.StringIO()):
                code = supervisor.supervise(self.root, 'production', run_child=child, sleep=sleeps.append)
        self.assertEqual(code, 0)
        self.assertEqual(len(children), 2)
        self.assertEqual(requests, ['GET']*4)
        self.assertEqual(sleeps, [60])
        self.assertEqual(original, self.client.read_bytes())


if __name__ == '__main__':
    unittest.main(verbosity=2)
