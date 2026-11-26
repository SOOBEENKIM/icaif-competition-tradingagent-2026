import datetime as dt
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('runner', ROOT / 'outputs/DeepAries_지속개선/사전검증_자동운영.py')
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


class RunnerTests(unittest.TestCase):
    def row(self, phase='validation', number=3):
        return dict(id=f'{phase}-2026-10-08-r{number}', phase=phase, status='SCHEDULED',
                    number=number, opens_at='2026-10-08T14:40:00+00:00',
                    deadline='2026-10-08T15:25:00+00:00',
                    execution_time='2026-10-08T15:30:00+00:00')

    def test_exclusive_deadline_and_official_exclusion(self):
        r = self.row()
        schedule = {'rounds': [self.row('official'), r]}
        self.assertEqual(runner.current_row(schedule, runner.timestamp(r['opens_at'])), r)
        self.assertIsNone(runner.current_row(schedule, runner.timestamp(r['deadline'])))
        self.assertIsNone(runner.current_row({'rounds': [self.row('official')]}, runner.timestamp(r['opens_at'])))
        r['status'] = 'CANCELLED'
        self.assertIsNone(runner.current_row(schedule, runner.timestamp(r['opens_at'])))

    def test_budget_survives_restart_and_never_refunds_failed_calls(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'credits.json'
            b = runner.Budget(path, 60)
            b.reserve(30)
            b = runner.Budget(path, 60)
            self.assertEqual(b.used, 30)
            b.reserve(30)
            with self.assertRaises(runner.AutomationError):
                b.reserve(30)
            self.assertEqual(json.loads(path.read_text())['reserved'], 60)

    def test_nonvalidation_and_final_never_reach_upload(self):
        session = object.__new__(runner.ValidationSession)
        with patch.object(runner.OriginalSession, '_submit') as submit:
            for phase, name, key in [('official', 'decision.json', 'decision:official:x'),
                                     ('final_submission', 'final_submission.json', 'final_submission'),
                                     ('registration', 'register.json', 'registration')]:
                with self.assertRaises(runner.AutomationError):
                    session._submit(key, b'{}', name, phase)
            submit.assert_not_called()
        with patch.object(runner.OriginalSession, '_decision') as submit:
            with self.assertRaises(runner.AutomationError):
                session._decision(b'{}', dict(phase='official', round_id='official-2026-10-12-r1'))
            submit.assert_not_called()

    def test_readonly_blocks_every_mutation(self):
        session = object.__new__(runner.ValidationSession)
        session.uploads_enabled = False
        with patch.object(runner.OriginalSession, '_request') as request:
            for method in ('POST', 'PUT', 'DELETE', 'PATCH'):
                with self.assertRaises(runner.AutomationError):
                    session._request(method, 'https://example.org')
            request.assert_not_called()

    def test_existing_slot_never_calls_feed_or_strategy(self):
        from unittest.mock import Mock
        schedule = {'rounds': [self.row()]}
        now = runner.timestamp('2026-10-08T15:12:00+00:00')
        session = Mock()
        session.schedule.return_value = schedule
        session._now.return_value = now
        session.state = {'operations': {}}
        session._occupied.return_value = True
        agent, feed = Mock(), Mock()
        result = runner.run_once(session, agent, feed, {'phase': 'validation', 'rounds': {}}, Path('/unused'), True, 900)
        self.assertEqual(result['status'], 'SLOT_CONSUMED')
        feed.snapshot.assert_not_called()
        agent.decide.assert_not_called()
        session._decision.assert_not_called()

    def test_saved_hold_does_not_upload_or_recompute(self):
        from unittest.mock import Mock
        r = self.row()
        session = Mock()
        session.schedule.return_value = {'rounds': [r]}
        session._now.return_value = runner.timestamp('2026-10-08T15:12:00+00:00')
        session.state = {'operations': {}}
        session._occupied.return_value = False
        agent, feed = Mock(), Mock()
        result = runner.run_once(session, agent, feed,
            {'phase': 'validation', 'rounds': {r['id']: {'action': 'HOLD'}}}, Path('/unused'), True, 900)
        self.assertEqual(result['status'], 'HOLD_NO_UPLOAD')
        agent.decide.assert_not_called()
        feed.snapshot.assert_not_called()
        session._decision.assert_not_called()

    def test_existing_model_identity_and_state_unchanged(self):
        state = runner.local_state()
        self.assertFalse(state['first'])
        self.assertEqual(state['next_clock'], 1)
        self.assertEqual(state['rounds']['validation-2026-10-08-r1']['action'], 'TRADE')

    def trade_fixture(self):
        from unittest.mock import Mock
        r = self.row()
        now = runner.timestamp('2026-10-08T15:12:00+00:00')
        account = {'cash': 1000000., 'positions': {s: 0. for s in runner.SYMBOLS}}
        session = Mock()
        session.schedule.return_value = {'rounds': [r]}
        session._now.return_value = now
        session.state = {'operations': {}}
        session._occupied.return_value = False
        session.portfolio.return_value = account
        session._team.return_value = {'team_id': 'test-team', 'team_token': 'test-secret'}
        session._decision.return_value = {'status': 'VALID'}
        agent, feed = Mock(), Mock()
        agent.peak, agent.first, agent.next_clock = 1000000., False, 3
        agent.decide.return_value = {'action': 'TRADE', 'weights': {s: .01 for s in runner.SYMBOLS}, 'cash_weight': .7}
        feed.snapshot.return_value = {'known_prices': [1.] * 30, 'as_of': now.isoformat(),
                                     'actual_received_at_utc': [now.isoformat()] * 30}
        return session, agent, feed, account

    def test_trade_uses_current_account_and_only_validation_payload(self):
        session, agent, feed, account = self.trade_fixture()
        with tempfile.TemporaryDirectory() as tmp:
            state = {'phase': 'validation', 'rounds': {}}
            result = runner.run_once(session, agent, feed, state, Path(tmp), True, 900)
            self.assertEqual(result['status'], 'NATIVE_CLIENT_RESULT')
            payload = session._decision.call_args.args[1]
            self.assertEqual(payload['phase'], 'validation')
            self.assertEqual(payload['round_id'], self.row()['id'])
            self.assertEqual(set(payload['weights']), set(runner.SYMBOLS))
            self.assertEqual(agent.decide.call_args.args[0]['cash'], account['cash'])
            self.assertTrue((Path(tmp) / 'agent_state.json').is_file())

    def test_account_change_during_inference_prevents_upload(self):
        session, agent, feed, account = self.trade_fixture()
        session.portfolio.side_effect = [account, {**account, 'cash': 999000.}]
        with tempfile.TemporaryDirectory() as tmp:
            state = {'phase': 'validation', 'rounds': {}}
            with self.assertRaises(runner.AutomationError):
                runner.run_once(session, agent, feed, state, Path(tmp), True, 900)
            session._decision.assert_not_called()
            self.assertEqual(state['rounds'], {})

    def test_recovery_list_excludes_official_and_finished_operations(self):
        from unittest.mock import Mock
        session = Mock()
        session.state = {'operations': {'decision:validation:one': {'state': 'submitted'},
            'decision:validation:two': {'state': 'finished'},
            'decision:official:three': {'state': 'submitted'}}}
        self.assertEqual([k for k, _ in runner.pending_validation(session)], ['decision:validation:one'])


if __name__ == '__main__':
    unittest.main(verbosity=2)
