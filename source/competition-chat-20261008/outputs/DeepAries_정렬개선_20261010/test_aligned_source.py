from pathlib import Path
import unittest,json,copy
import numpy as np,pandas as pd
from aligned_head import build_feature_bars,SYMBOLS
ROOT=Path(__file__).resolve().parent

class SourceTests(unittest.TestCase):
    def setUp(self):
        self.o=dict(round_id='mock-2026-09-17-r2',session_date='2026-09-17',round_number=2,as_of='2026-09-17T14:17:00Z',decision_cutoff_utc_exclusive='2026-09-17T14:25:00Z',daily_last_session='2026-09-16')
        seq=[dict(bar_start_utc=t.isoformat(),open=100.,high=101.,low=99.,close=100.2,volume=10.) for t in pd.date_range('2026-09-17T13:30:00Z',periods=30,freq='min')];self.bars={s:copy.deepcopy(seq) for s in SYMBOLS}
    def build(self,o=None,b=None):return build_feature_bars(o or self.o,b or self.bars,np.full(30,100.),np.full(30,1300.))
    def test_full_window_has_exact_anchor_and_no_future_bar(self):
        r=self.build();self.assertEqual(r['aligned_status'],'ok');self.assertEqual(set(r['aligned_source_ends_utc']),{'2026-09-17T14:00:00+00:00'});self.assertFalse(r['aligned_future_prices_used'])
    def test_future_price_injection_changes_nothing(self):
        b=copy.deepcopy(self.bars)
        for s in SYMBOLS:b[s].append(dict(bar_start_utc='2026-09-17T14:15:00Z',open=9999.,high=9999.,low=9999.,close=9999.,volume=999999.))
        self.assertEqual(self.build(),self.build(b=b))
    def test_volume_definition_is_the_same_without_daily_reference(self):
        a=self.build();b=build_feature_bars(self.o,self.bars,np.full(30,100.),np.full(30,13000000.));self.assertEqual(a,b)
        self.assertAlmostEqual(a['aligned_intraday'][0][3],float(np.log1p(300)/20),places=7)
    def test_missing_duplicate_invalid_and_late_inputs_are_rejected(self):
        bad=[];b=copy.deepcopy(self.bars);b['AAPL'].pop();bad.append((self.o,b));b=copy.deepcopy(self.bars);b['AAPL'].append(copy.deepcopy(b['AAPL'][0]));bad.append((self.o,b));b=copy.deepcopy(self.bars);b['AAPL'][0]['low']=102.;bad.append((self.o,b));o=dict(self.o,as_of='2026-09-17T13:59:00Z');bad.append((o,self.bars))
        for o,b in bad:self.assertEqual(self.build(o,b)['aligned_status'],'fallback')
    def test_first_round_requires_immediately_previous_session(self):
        o=dict(self.o,round_number=1,as_of='2026-09-17T13:00:00Z',decision_cutoff_utc_exclusive='2026-09-17T13:10:00Z');b=copy.deepcopy(self.bars)
        for s in SYMBOLS:
            for row,t in zip(b[s],pd.date_range('2026-09-16T19:30:00Z',periods=30,freq='min')):row['bar_start_utc']=t.isoformat()
        self.assertEqual(self.build(o,b)['aligned_status'],'ok')
        o['daily_last_session']='2026-09-15';self.assertEqual(self.build(o,b)['aligned_status'],'fallback')

if __name__=='__main__':
    r=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(SourceTests));(ROOT/'aligned_source_tests.json').write_text(json.dumps(dict(passed=r.wasSuccessful(),tests=r.testsRun,failures=len(r.failures),errors=len(r.errors),network_calls=0,uploads=0),indent=2)+'\n');raise SystemExit(0 if r.wasSuccessful() else 1)
