import copy,datetime as dt,hashlib,json,sys,unittest
from pathlib import Path
import httpx,numpy as np
ROOT=Path(__file__).resolve().parent;sys.path.insert(0,str(ROOT/'runtime/agent'))
from round_news import select,parse_rss
from round_llm import validate,adjustment,digest,PROMPT,classify,payload,normalize_opinion


def data():
    return dict(mode='news',news=[dict(news_id='news_A',asset_ids=[2])])

def opinion():
    return dict(assets=[dict(asset_id=i,score=0.,confidence=.5,novelty=1.,priced_in=0.,evidence_ids=[],thesis='No supplied evidence',counterargument='Unknown') for i in range(30)])


class Tests(unittest.TestCase):
    def test_future_news_excluded(self):
        r=dict(id='x',headline='event',asset_ids=[],source_domain='example.org',published_at_utc='2026-10-08T14:01:00Z',received_at_utc='2026-10-10T10:00:00Z')
        self.assertEqual(select([r],'2026-10-08T14:00:00Z',retrospective=True),[])

    def test_live_receipt_not_backdated(self):
        r=dict(id='x',headline='event',asset_ids=[],source_domain='example.org',published_at_utc='2026-10-08T13:00:00Z',received_at_utc='2026-10-10T10:00:00Z')
        self.assertEqual(select([r],'2026-10-08T14:00:00Z'),[])
        self.assertEqual(select([r],'2026-10-08T14:00:00Z',retrospective=True)[0]['timestamp_quality'],'retrospective_publication_proxy')

    def test_no_fabricated_news_id(self):
        x=opinion();x['assets'][2].update(score=1,evidence_ids=['news_fake'])
        with self.assertRaises(ValueError):validate(x,data())

    def test_cross_asset_news_rejected(self):
        x=opinion();x['assets'][3].update(score=1,evidence_ids=['news_A'])
        with self.assertRaises(ValueError):validate(x,data())

    def test_price_alone_cannot_claim_news_contribution(self):
        x=opinion();x['assets'][2].update(score=1,evidence_ids=['price_2'])
        with self.assertRaises(ValueError):validate(x,data())

    def test_duplicate_assets_rejected(self):
        x=opinion();x['assets'][-1]['asset_id']=0
        with self.assertRaises(ValueError):validate(x,data())

    def test_nan_rejected(self):
        x=opinion();x['assets'][0]['confidence']=float('nan')
        with self.assertRaises(ValueError):validate(x,data())

    def test_stale_opinion_hash_rejected(self):
        x=opinion();x.update(status='ok',input_sha256='wrong',prompt_sha256=hashlib.sha256(PROMPT.encode()).hexdigest())
        with self.assertRaises(ValueError):adjustment(x,data(),.001)

    def test_already_priced_in_zero_effect(self):
        d=data();x=opinion();x['assets'][2].update(score=1,confidence=1,priced_in=1,evidence_ids=['news_A'])
        x.update(status='ok',input_sha256=digest(d),prompt_sha256=hashlib.sha256(PROMPT.encode()).hexdigest())
        np.testing.assert_array_equal(adjustment(x,d,.002),np.zeros(30))

    def test_actual_opinion_changes_expected_return(self):
        d=data();x=opinion();x['assets'][2].update(score=-1,confidence=1,evidence_ids=['news_A'])
        x.update(status='ok',input_sha256=digest(d),prompt_sha256=hashlib.sha256(PROMPT.encode()).hexdigest())
        self.assertEqual(adjustment(x,d,.001)[2],-.001)

    def test_payload_excludes_account_and_outcomes(self):
        o=dict(joint_metadata=np.zeros((30,10)).tolist(),hourly_intraday=np.zeros((31,6)).tolist(),round_number=3,cash=123,shares=[99]*30,future_returns=[.9]*30,team_token='PRIVATE')
        text=json.dumps(payload(o,[],'price_only'))
        self.assertNotIn('PRIVATE',text);self.assertNotIn('future_returns',text);self.assertNotIn('123',text)

    def test_refused_service_fallback_no_retry(self):
        calls=[]
        def handler(request):calls.append(request);return httpx.Response(429,json={})
        reply=classify(data(),'test-key',transport=httpx.MockTransport(handler))
        self.assertEqual(reply['status'],'fallback');self.assertEqual(len(calls),1)

    def test_baseline_exact_fallback_when_no_actual_llm(self):
        path=next((ROOT/'inputs').glob('*_price_only.json'),None)
        if path is None:self.skipTest('Causal inputs are still being prepared')
        from policy import Agent as Base
        from round_news_agent import Agent as New
        o=json.loads(path.read_text())['observation'];o.update(cash=1e6,shares=[0]*30)
        a,b=Base().decide(o),New().decide(o)
        self.assertEqual(a['action'],b['action']);self.assertEqual(a['weights'],b['weights'])

    def test_one_unsupported_asset_does_not_discard_valid_news(self):
        x=opinion();x['assets'][2].update(score=.5,evidence_ids=['news_A'])
        x['assets'][3].update(score=.8,evidence_ids=['news_fake'])
        y,rejected,repaired=normalize_opinion(x,data())
        self.assertEqual(y['assets'][2]['score'],.5);self.assertEqual(y['assets'][3]['score'],0)
        self.assertEqual(rejected[0]['asset_id'],3);self.assertEqual(repaired,[])

    def test_price_citation_repair_requires_explicit_own_id(self):
        x=opinion();x['assets'][0].update(score=.3,evidence_ids=[],thesis='Trend in price_0')
        x['assets'][1].update(score=.4,evidence_ids=[],thesis='Trend in price_0')
        y,rejected,repaired=normalize_opinion(x,dict(mode='price_only',news=[]))
        self.assertEqual(y['assets'][0]['evidence_ids'],['price_0']);self.assertEqual(y['assets'][1]['score'],0)
        self.assertEqual(repaired,[0])

    def test_trust_bound_including_news_abstention(self):
        key='validation-2026-10-08-r7_news';path=ROOT/'actual_llm_outputs'/(key+'.json')
        if not path.exists():self.skipTest('Actual API reply pending')
        signal=json.loads(path.read_text())
        if signal['status']!='ok':self.skipTest('No valid API opinion')
        from policy import Agent as Base,SYMBOLS
        from round_news_agent import Agent as New
        frozen=json.loads((ROOT/'inputs'/(key+'.json')).read_text());o=dict(frozen['observation'],cash=1e6,shares=[0]*30)
        a=Base().decide(o);b=New(.002,trust_l1=.025).decide(dict(o,round_llm_payload=frozen['payload'],round_llm_signal=signal))
        w=lambda x:np.array([x['weights'][s] for s in SYMBOLS]) if x['weights'] else np.zeros(30)
        self.assertLessEqual(float(abs(w(a)-w(b)).sum()),.025+1e-10)


if __name__=='__main__':unittest.main()
