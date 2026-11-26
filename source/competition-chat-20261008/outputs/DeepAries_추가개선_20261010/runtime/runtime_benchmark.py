from pathlib import Path
import json
from policy import Agent
ROOT=Path(__file__).resolve().parent.parent
class RuntimeBenchmark(Agent):
 def __init__(self,use_llm):super().__init__();self.use_llm=use_llm
 def decide(self,o):
  if self.use_llm:o=dict(o,llm_signal=json.loads((ROOT/'llm_v3'/(o['session_date']+'.json')).read_text()))
  return super().decide(o)
