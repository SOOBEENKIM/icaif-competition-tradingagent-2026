"""가상 원장으로 보고의 금액·미확정·누락·비밀값 제외를 검사한다. 네트워크 호출 없음."""
from decimal import Decimal
import json
import unittest

import collect_rounds as c


class ReportTests(unittest.TestCase):
    def setUp(self):
        self.ids = [f'official-2026-10-14-r{i}' for i in range(1, 4)]
        self.schedule = {'current_time': '2026-10-14T20:30:00+00:00', 'rounds': [
            {'id': rid, 'phase': 'official', 'number': i, 'status': 'COMPLETED',
             'deadline': f'2026-10-14T{12+i}:25:00+00:00',
             'execution_time': f'2026-10-14T{12+i}:30:00+00:00'}
            for i, rid in enumerate(self.ids, 1)]}
        self.ledger = {'team_id': 'DO_NOT_EXPOSE', 'totals': {'total_fees': '1'},
                       'rounds': [{'round_id': rid, 'decision_status': 'VALID' if i == 0 else 'MISSING',
                                   'fee': '1' if i == 0 else '0'} for i, rid in enumerate(self.ids)],
                       'transactions': [{'round_id': self.ids[0], 'symbol': 'MSFT', 'side': 'BUY',
                                         'shares_delta': '1.23456789', 'price': '100',
                                         'notional': '123.456789', 'fee': '1', 'team_token': 'DO_NOT_EXPOSE'}],
                       'nav_history': [{'kind': 'INITIAL', 'as_of': '2026-10-14T13:00:00+00:00',
                                        'nav': '1000', 'cash': '1000'}]}
        for i, rid in enumerate(self.ids):
            self.ledger['nav_history'].append({'kind': 'ROUND', 'event_key': rid,
                'as_of': self.schedule['rounds'][i]['execution_time'],
                'nav': str([999, 1009, 1010][i]), 'cash': '99.9'})
        self.ledger['nav_history'].append({'kind': 'CLOSE', 'as_of': '2026-10-14T20:00:00+00:00',
                                          'nav': '1008', 'cash': '99.9'})
        self.local = {'rounds': {self.ids[0]: {'action': 'TRADE', 'as_of': '2026-10-14T13:20:00+00:00'},
                                 self.ids[1]: {'action': 'HOLD', 'as_of': '2026-10-14T14:20:00+00:00'}},
                      'account_identity': 'DO_NOT_EXPOSE'}
        self.client = {'operations': {'decision:official:' + self.ids[0]: {
            'submission_id': 1, 'payload_base64': 'DO_NOT_EXPOSE',
            'result': {'validation_status': 'VALID', 'team_token': 'DO_NOT_EXPOSE'}}}}
        self.service = {'ActiveState': 'active', 'SubState': 'running', 'UnitFileState': 'enabled'}

    def snapshot(self):
        return c.build_snapshot(self.schedule, self.ledger, self.local, self.client, self.service)

    def test_fee_and_hold_market_return(self):
        first, hold, _ = self.snapshot()['events']
        self.assertEqual(Decimal(first['return_pct']), Decimal('-.1'))
        self.assertAlmostEqual(float(hold['return_pct']), 10/999*100)
        self.assertEqual(Decimal(hold['cumulative_return_pct']), Decimal('.9'))
        self.assertAlmostEqual(float(hold['cash_weight_pct']), 99.9/1009*100)
        self.assertEqual(first['trades'][0]['shares_delta'], '1.23456789')

    def test_missing_decision_is_not_hold(self):
        snap = self.snapshot()
        self.assertEqual(snap['events'][1]['status'], 'HOLD 평가 완료')
        self.assertIn('판단 기록 없음', snap['events'][2]['status'])
        self.assertTrue(any(self.ids[2] in x and '판단 기록 없음' in x for x in snap['alerts']))

    def test_no_nav_is_not_complete(self):
        self.ledger['nav_history'] = [x for x in self.ledger['nav_history'] if x.get('event_key') != self.ids[1]]
        row = self.snapshot()['events'][1]
        self.assertFalse(row['ready'])
        self.assertIsNone(row['return_pct'])

    def test_close_is_separate_from_round(self):
        snap = self.snapshot()
        self.assertEqual(snap['events'][-1]['nav'], '1010')
        self.assertEqual(snap['latest_account']['nav'], '1008')
        self.assertEqual(snap['latest_account']['valuation_kind'], 'CLOSE')

    def test_revision_stable_until_results_change(self):
        before = self.snapshot()['events'][1]['revision']
        self.schedule['current_time'] = '2026-10-14T20:35:00+00:00'
        self.assertEqual(before, self.snapshot()['events'][1]['revision'])
        self.ledger['nav_history'][2]['nav'] = '1007'
        self.assertNotEqual(before, self.snapshot()['events'][1]['revision'])

    def test_private_fields_do_not_leave_process(self):
        encoded = json.dumps(self.snapshot())
        self.assertNotIn('DO_NOT_EXPOSE', encoded)
        self.assertNotIn('team_token', encoded)
        self.assertNotIn('payload_base64', encoded)

    def test_non_get_requests_blocked(self):
        session = c.report.ReadOnlySession.__new__(c.report.ReadOnlySession)
        for method in ['POST', 'PUT', 'PATCH', 'DELETE']:
            with self.assertRaises(c.report.AutomationError):
                session._request(method, 'https://example.invalid')

    def test_cancelled_round_not_missing(self):
        self.schedule['rounds'][2]['status'] = 'CANCELLED'
        snap = self.snapshot()
        self.assertEqual(snap['events'][2]['status'], '공식 취소')
        self.assertFalse(any(self.ids[2] in x and '판단 기록 없음' in x for x in snap['alerts']))


if __name__ == '__main__':
    unittest.main()
