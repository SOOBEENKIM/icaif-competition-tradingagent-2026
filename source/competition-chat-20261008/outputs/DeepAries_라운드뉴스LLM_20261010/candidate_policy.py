"""Actual API-output ablations. Missing opinions preserve the baseline exactly."""
import json
import re
from pathlib import Path
from policy import Agent as BaselineAgent
from round_news_agent import Agent as NewsAgent
from round_llm import payload,digest
ROOT=Path(__file__).resolve().parent


class CandidateAgent:
    def __init__(self,variant):
        self.variant=variant
        if variant=='runtime_baseline':self.mode=None;self.core=BaselineAgent()
        else:
            self.mode='price_only' if 'price_only' in variant else 'news'
            strength=float(re.search(r'_(5|10|20)bp',variant).group(1))/10000
            self.core=NewsAgent(strength,trust_l1=.025 if variant.endswith('_trust25') else None)

    def decide(self,o):
        if self.mode is None:return self.core.decide(o)
        key=o['round_id']+'_'+self.mode
        frozen=json.loads((ROOT/'inputs'/(key+'.json')).read_text())
        data=payload(o,frozen['payload']['news'],self.mode)
        if digest(data)!=frozen['input_sha256']:raise ValueError('Replay LLM features differ from frozen causal input')
        path=ROOT/'actual_llm_outputs'/(key+'.json')
        signal=json.loads(path.read_text()) if path.exists() else dict(status='fallback',reason='actual_API_opinion_not_available')
        answer=self.core.decide(dict(o,round_llm_signal=signal,round_llm_payload=data))
        answer['detail']['round_llm_reply_status']=signal.get('status')
        answer['detail']['round_llm_news_count']=len(data['news'])
        return answer
