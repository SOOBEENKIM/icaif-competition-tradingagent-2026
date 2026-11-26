"""특정 대회 라운드에 묶인 읽기 전용 가격·뉴스·공시 조회."""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from competition_data import RoundData


def clean(value):
    if isinstance(value,dict):
        return {k:clean(v) for k,v in value.items()}
    if isinstance(value,list):
        return [clean(x) for x in value]
    if value is None or value is pd.NaT or (isinstance(value,(float,np.floating)) and not math.isfinite(value)):
        return None
    if isinstance(value,pd.Timestamp):
        return value.isoformat()
    if isinstance(value,np.generic):
        return value.item()
    return value


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--round-id",required=True)
    parser.add_argument("--ticker",required=True)
    parser.add_argument("--news-mode",choices=["strict","lagged"],default="strict")
    args=parser.parse_args()
    print(json.dumps(clean(RoundData(args.round_id,args.news_mode).snapshot(args.ticker)),ensure_ascii=False,allow_nan=False,indent=2))
