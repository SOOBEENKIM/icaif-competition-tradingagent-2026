"""Read-only public-price hindsight review. Never imports or changes the live agent."""
import concurrent.futures
import csv
import datetime as dt
import html.parser
import json
import math
from pathlib import Path
from zoneinfo import ZoneInfo

import requests

BASE = Path('/Users/soobeenkim/Documents/Codex/2026-10-08/https-app-notion-com-p-2026')
AGENT = BASE / 'outputs/DeepAries_지속개선/agent'
OUT = BASE / 'outputs/DeepAries_지속개선/2026-10-08_시장회고'
RAW = BASE / 'work/oct8_public_price_sources'
SYMBOLS = ['AAPL','MSFT','NVDA','INTC','CRM','JPM','BAC','GS','V','PYPL','LLY','JNJ','UNH','PFE','TMO','AMZN','TSLA','WMT','NKE','KO','CAT','GE','BA','XOM','CVX','GOOGL','META','DIS','T','NEE']
ET = ZoneInfo('America/New_York')
START = int(dt.datetime(2026,10,8,9,30,tzinfo=ET).timestamp())
END = int(dt.datetime(2026,10,8,16,1,tzinfo=ET).timestamp())

class Rows(html.parser.HTMLParser):
    def __init__(self):
        super().__init__(); self.rows=[]; self.row=None; self.cell=None
    def handle_starttag(self, tag, attrs):
        if tag == 'tr': self.row=[]
        elif tag == 'td' and self.row is not None: self.cell=[]
    def handle_data(self, text):
        if self.cell is not None: self.cell.append(text)
    def handle_endtag(self, tag):
        if tag == 'td' and self.cell is not None:
            self.row.append(''.join(self.cell).strip()); self.cell=None
        elif tag == 'tr' and self.row is not None:
            self.rows.append(self.row); self.row=None

def fetch(symbol):
    result={'symbol':symbol,'daily_url':f'https://stockanalysis.com/stocks/{symbol.lower()}/history/','minute_url':f'https://query1.finance.yahoo.com/v8/finance/chart/{symbol}'}
    headers={'User-Agent':'Mozilla/5.0'}
    try:
        saved=RAW/f'{symbol}_daily.html'
        if not saved.exists():
            r=requests.get(result['daily_url'],timeout=20);r.raise_for_status()
            saved.write_text(r.text)
        parser=Rows();parser.feed(saved.read_text())
        for row in parser.rows:
            if row and row[0] in ('Oct 8, 2026','Oct 7, 2026'):
                vals=[float(v.replace(',','').replace('%','')) for v in row[1:]]
                if len(vals)<7: raise ValueError('Incomplete daily row')
                key='daily' if row[0]=='Oct 8, 2026' else 'previous_daily'
                result[key]=dict(date=row[0],open=vals[0],high=vals[1],low=vals[2],close=vals[3],adj_close=vals[4],change_pct=vals[5],volume=vals[6])
        if 'daily' not in result: raise ValueError('No Oct 8 daily row')
    except Exception as e: result['daily_error']=type(e).__name__+': '+str(e)
    try:
        saved=RAW/f'{symbol}_minute.json'
        if not saved.exists():
            r=requests.get(result['minute_url'],params={'period1':START,'period2':END,'interval':'1m','includePrePost':'false'},headers=headers,timeout=20);r.raise_for_status()
            saved.write_text(json.dumps(r.json()))
        doc=json.loads(saved.read_text())
        if doc['chart'].get('error'):raise ValueError(str(doc['chart']['error']))
        chart=doc['chart']['result'][0]
        if chart['meta']['symbol']!=symbol:raise ValueError('Wrong symbol')
        q=chart['indicators']['quote'][0]
        result['round_opens']={};result['minute_rows']=len(chart.get('timestamp',[]))
        if len(set(chart['timestamp']))!=len(chart['timestamp']):raise ValueError('Duplicate timestamps')
        for i,t in enumerate(chart['timestamp']):
            when=dt.datetime.fromtimestamp(t,ET)
            if when.date()!=dt.date(2026,10,8):raise ValueError('Wrong session date')
            if when.minute==30 and 9<=when.hour<=15:
                value=q['open'][i]
                if value is None or not math.isfinite(value) or value<=0:raise ValueError('Invalid round open')
                result['round_opens'][str(when.hour-8)]=value
        if set(result['round_opens'])!=set(map(str,range(1,8))):raise ValueError('Missing round open')
    except Exception as e:result['minute_error']=type(e).__name__+': '+str(e)
    return result

def main():
    RAW.mkdir(parents=True,exist_ok=True);OUT.mkdir(parents=True,exist_ok=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        data=list(pool.map(fetch,SYMBOLS))
    (RAW/'fetch_results.json').write_text(json.dumps(data,ensure_ascii=False,indent=2))
    valid=[d for d in data if 'daily_error' not in d and 'minute_error' not in d]
    for d in valid:
        close=d['daily']['close']
        d['round_to_close_pct']={k:100*(close/v-1) for k,v in d['round_opens'].items()}
        d['open_to_close_pct']=100*(close/d['daily']['open']-1)
        choices=[]
        for i in range(1,8):
            for j in range(i+1,8):
                # Buy and sell fees each 0.1% of notional. No leverage/shorting.
                ratio=d['round_opens'][str(j)]/d['round_opens'][str(i)]
                choices.append((100*(ratio*.999/1.001-1),i,j))
        d['best_round_pair_after_two_fees']=max(choices)
        d['sell_from_r1_gross_pct']={k:100*(v/d['round_opens']['1']-1) for k,v in d['round_opens'].items() if k!='1'}
    ranked=sorted(valid,key=lambda d:d['round_to_close_pct']['1'],reverse=True)
    fields=['symbol','daily_open','close','previous_close_change_pct','r1_buy_to_close_pct','r2_buy_to_close_pct']+[f'r{i}_open' for i in range(1,8)]
    with (OUT/'30종목_라운드가격_회고.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
        for d in ranked:
            row=dict(symbol=d['symbol'],daily_open=d['daily']['open'],close=d['daily']['close'],previous_close_change_pct=d['daily']['change_pct'],r1_buy_to_close_pct=d['round_to_close_pct']['1'],r2_buy_to_close_pct=d['round_to_close_pct']['2'])
            row.update({f'r{i}_open':d['round_opens'][str(i)] for i in range(1,8)});w.writerow(row)
    last=json.loads((AGENT/'manual_private/validation/rounds/validation-2026-10-08-r7/trace.json').read_text())['observation']
    close_by_symbol={d['symbol']:d['daily']['close'] for d in valid}
    portfolio={s:q for s,q in zip(SYMBOLS,last['shares']) if q}
    marked=last['cash']+sum(q*close_by_symbol[s] for s,q in portfolio.items())
    # Counterfactual purchase starts in cash; costs reduce the NAV available for targets.
    def scenario(weights, buyround=1, sellround=None):
        purchase_nav=1_000_000/(1+.001*sum(weights.values()))
        cash=purchase_nav*(1-sum(weights.values()))
        amount=cash
        for s,w in weights.items():
            d=next(x for x in valid if x['symbol']==s)
            exitprice=d['daily']['close'] if sellround is None else d['round_opens'][str(sellround)]*.999
            amount+=purchase_nav*w*exitprice/d['round_opens'][str(buyround)]
        return dict(weights=weights,buy_round=buyround,sell_round=sellround,nav=amount,return_pct=100*(amount/1e6-1))
    scenarios=[scenario({'NVDA':.3,'LLY':.3}),scenario({'NVDA':.3,'LLY':.3},sellround=2),scenario({'NVDA':.3,'LLY':.3},sellround=3),scenario({'XOM':.3,'CVX':.3}),scenario({ranked[0]['symbol']:.3,ranked[1]['symbol']:.3}),scenario({s:1/31 for s in SYMBOLS})]
    report=dict(session='2026-10-08 America/New_York',retrieved_at=dt.datetime.now(dt.timezone.utc).isoformat(),purpose='Hindsight diagnostic only; not an out-of-sample strategy evaluation',sources='Yahoo 1-minute OPEN at exact round boundaries plus Stock Analysis daily closing prices; organizer feed agreement not verified',valid_symbols=len(valid),errors=[{k:v for k,v in d.items() if k.endswith('error') or k=='symbol'} for d in data if 'daily_error' in d or 'minute_error' in d],prices=data,rank_r1=[d['symbol'] for d in ranked],scenarios=scenarios,actual_account=dict(account_observed_at=last['as_of'],cash=last['cash'],shares=portfolio,marked_with_public_close_nav=marked,marked_with_public_close_return_pct=100*(marked/1e6-1),is_official_nav=False))
    (OUT/'분석_근거.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
    print('valid',len(valid),'errors',report['errors'])
    print('RANK symbol r1_to_close r2_to_close previous_close_change')
    for d in ranked:print(d['symbol'],round(d['round_to_close_pct']['1'],4),round(d['round_to_close_pct']['2'],4),d['daily']['change_pct'])
    for s in ['NVDA','LLY']:
        d=next(x for x in valid if x['symbol']==s);print('OWN',s,d['round_opens'],d['sell_from_r1_gross_pct'])
    print('SCENARIOS',json.dumps(scenarios));print('ACTUAL_PUBLIC_MARK',json.dumps(report['actual_account']))
    print('BEST_PAIRS',[(d['symbol'],d['best_round_pair_after_two_fees']) for d in sorted(valid,key=lambda d:d['best_round_pair_after_two_fees'][0],reverse=True)[:5]])

if __name__=='__main__':main()
