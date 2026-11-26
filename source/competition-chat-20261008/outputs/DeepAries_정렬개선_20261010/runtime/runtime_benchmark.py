from policy import Agent
from pathlib import Path
import json
class RuntimeBenchmark(Agent):
 def __init__(self,use_llm):super().__init__();self.use_llm=use_llm
 def decide(self,o):
  from replay_fixture import enrich_fixture
  return super().decide(enrich_fixture(o,self.use_llm))
