"""Explicit holdings decoding and corroboration, never infer cash on failure.

Nonempty transport variants are supported but remain unobserved on this real
team until its first execution. An undocumented/ambiguous row is rejected.
"""
import math
from decimal import Decimal
import numpy as np

def number(v):
    # The official client parses JSON number tokens as Decimal.
    if isinstance(v,bool) or not isinstance(v,(str,int,float,Decimal)):raise ValueError('Invalid accounting number')
    v=float(v)
    if not math.isfinite(v) or v<0:raise ValueError('Nonfinite/negative accounting number')
    return v

def decode(portfolio,symbols,prices):
    if not isinstance(portfolio,dict) or 'cash' not in portfolio:raise ValueError('Unknown portfolio cash schema')
    cash=number(portfolio['cash']);positions=portfolio.get('positions',portfolio.get('holdings'))
    permitted=set(symbols);current=portfolio.get('current_weights');mode='FULL_SYMBOL_DICTIONARY'
    reported_nav=number(portfolio['nav']) if 'nav' in portfolio else None
    canonical=portfolio.get('ledger_holdings')
    if canonical is not None:
        # The real official ledger observed on Oct7 supplies all 30 explicit
        # symbol/shares records, including zero positions. No sparse inference.
        if not isinstance(canonical,list) or len(canonical)!=len(symbols):raise ValueError('Incomplete official ledger holdings')
        values={}
        for item in canonical:
            if not isinstance(item,dict) or item.get('symbol') not in permitted or 'shares' not in item or item['symbol'] in values:
                raise ValueError('Unknown/duplicate canonical ledger holding')
            values[item['symbol']]=number(item['shares'])
        if set(values)!=permitted:raise ValueError('Official ledger universe mismatch')
        if not isinstance(current,dict) or not set(current).issubset(permitted):raise ValueError('Unknown official current weights')
        if {k for k,v in values.items() if v>0}!={k for k,v in current.items() if number(v)>0}:
            raise ValueError('Official shares/weights disagree')
        positions=values;mode='OBSERVED_OFFICIAL_DENSE_LEDGER_SHARES'
    if isinstance(positions,list):
        mode='EXPLICIT_POSITION_LIST';pos={}
        for item in positions:
            if not isinstance(item,dict) or item.get('symbol') not in permitted or item['symbol'] in pos:
                raise ValueError('Unknown/duplicate position symbol')
            names=[k for k in ('shares','quantity') if k in item]
            if not names:raise ValueError('Position must identify shares/quantity explicitly')
            values=[number(item[k]) for k in names]
            if any(v!=values[0] for v in values):raise ValueError('Conflicting position quantity fields')
            pos[item['symbol']]=values[0]
        if set(pos)!=permitted:
            if not isinstance(current,dict) or not set(current).issubset(permitted):
                raise ValueError('Sparse positions require corroborating current weights')
            weights={k:number(v) for k,v in current.items()}
            if any(v>1 for v in weights.values()) or sum(weights.values())>1+1e-10:
                raise ValueError('Invalid current account weights')
            if {k for k,v in pos.items() if v>0}!={k for k,v in weights.items() if v>0}:
                raise ValueError('Holdings/weight symbols conflict')
            if reported_nav is None or reported_nav<=0 or cash>reported_nav+1e-6:
                raise ValueError('Sparse positions require valid NAV')
            if abs(sum(weights.values())-(1-cash/reported_nav))>2e-6:
                raise ValueError('Current weights/cash/NAV conflict')
            if not pos and abs(reported_nav-cash)>max(1e-8,cash*1e-12):
                raise ValueError('Empty positions conflict with NAV')
        positions={s:pos.get(s,0.) for s in symbols}
    if not isinstance(positions,dict) or set(positions)!=permitted:
        raise ValueError('Unknown/incomplete holdings dictionary')
    shares=[]
    for s in symbols:
        row=positions[s]
        if isinstance(row,dict):
            keys=[k for k in ('shares','quantity') if k in row]
            if not keys:raise ValueError('Unknown holding quantity schema')
            vals=[number(row[k]) for k in keys]
            if any(v!=vals[0] for v in vals):raise ValueError('Conflicting holding quantities')
            row=vals[0]
        shares.append(number(row))
    shares=np.asarray(shares);prices=np.asarray(prices,dtype=float)
    if prices.shape!=(30,) or not np.isfinite(prices).all() or prices.min()<=0:raise ValueError('Invalid completed prices')
    nav=cash+shares@prices
    if nav<=0:raise ValueError('Nonpositive marked account')
    return shares*prices/nav,{'cash':cash,'shares':shares.tolist(),'past_price_nav':float(nav),
               'reported_nav':reported_nav,'holdings_transport':mode,
               'valuation_basis':'prior completed close; not current execution quote',
               'real_nonempty_list_observed':False}
