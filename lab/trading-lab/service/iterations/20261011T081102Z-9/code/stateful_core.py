"""명시적 자기 상태 입력. 상태 전이의 기울기는 두 arm 모두 끊는다."""
from datetime import datetime
from zoneinfo import ZoneInfo
import numpy as np
import torch

class StatefulPortfolio(torch.nn.Module):
    def __init__(self,state_scale=1.):
        super().__init__()
        self.state_scale=float(state_scale)
        self.stock=torch.nn.Sequential(torch.nn.Linear(20,64),torch.nn.Tanh(),torch.nn.Linear(64,32),torch.nn.Tanh(),torch.nn.Linear(32,1))
        self.cash=torch.nn.Sequential(torch.nn.Linear(19,32),torch.nn.Tanh(),torch.nn.Linear(32,1))
        for head in (self.stock,self.cash):
            torch.nn.init.zeros_(head[-1].weight);torch.nn.init.zeros_(head[-1].bias)
    def forward(self,x,state):
        state=state*self.state_scale
        own=state[:,:30].unsqueeze(-1);cash=state[:,30:].unsqueeze(1).expand(-1,30,-1)
        stock=self.stock(torch.cat((x,own,cash),dim=-1)).squeeze(-1)
        c=self.cash(torch.cat((x.mean(1),state[:,30:]),dim=-1))
        w=torch.softmax(torch.cat((stock,c),dim=-1),dim=-1)
        s=w[:,:30].clamp(max=.30)
        return torch.cat((s,1-s.sum(-1,keepdim=True)),dim=-1)

def stamp(day,clock):
    return datetime.fromisoformat(str(day)+'T'+clock).replace(tzinfo=ZoneInfo('America/New_York')).isoformat()

def rollout(model,x,data,mask,mode,device):
    """미래 평가NAV용 가격을 결정 시점의 관측 버퍼에 넣지 않는다.

    직전 세션의 마지막 관측까지만 상태에 넣고, 결정 이후 당일open에서 체결한다.
    """
    indices=np.flatnonzero(mask);ci=data['calendar_index'][indices].astype(int)
    rows=dict(zip(ci.tolist(),indices.tolist()));calendar=data['calendar_dates'].astype(str)
    opens=data['calendar_open'];closes=data['calendar_last_close'];close_times=data['calendar_last_close_time'].astype(str)
    cash=1e6;q=np.zeros(30);last=np.full(30,np.nan);times=np.array(['']*30,dtype=object)
    def observe(px,time):
        good=np.isfinite(px)&(px>0);last[good]=px[good];times[good]=time
    for j in range(int(ci[0])):
        observe(opens[j],stamp(calendar[j],'09:30:00'));observe(closes[j],close_times[j])
    targets=[];states=[];records=[]
    model.eval()
    with torch.no_grad():
        for j in range(int(ci[0]),int(ci[-1])+1):
            target=None
            if j in rows:
                i=rows[j];decision=str(data['decision_time'][i]);cut=datetime.fromisoformat(decision)
                if not np.isfinite(last).all() or any(datetime.fromisoformat(str(t))>=cut for t in times):raise ValueError('의사결정 이전 관측가격 계약 위반')
                nav=cash+q@last;state=np.r_[q*last/nav,cash/nav]
                given=state if mode=='real' else np.zeros(31)
                target=model(torch.tensor(x[i:i+1],dtype=torch.float32,device=device),torch.tensor(given[None],dtype=torch.float32,device=device)).detach().cpu().numpy()[0].astype(float)
                if not np.isfinite(target).all() or (target< -1e-8).any() or (target[:30]>.3+1e-7).any() or abs(target.sum()-1)>1e-5:raise ValueError('비중 계약 위반')
                # 고정 엔진의 수치 투영과 같은 방식. 상태에는 cap을 적용하지 않는다.
                stocks=np.clip(target[:30],0,.3);stocks/=max(1.,float(stocks.sum()));target=np.r_[stocks,1-stocks.sum()]
                states.append(state);targets.append(target)
                records.append({'row_index':i,'calendar_index':j,'decision_time':decision,'source_times':times.tolist(),'state':state.tolist(),'shares':q.tolist(),'cash':float(cash),'target':target.tolist()})
            good=np.isfinite(opens[j])&(opens[j]>0)
            observe(opens[j],stamp(calendar[j],'09:30:00'))
            if target is not None and good.all():
                before=float(cash+q@last);lo,hi=0.,before
                for _ in range(60):
                    mid=(lo+hi)/2
                    if mid+.001*np.abs(target[:30]*mid-q*last).sum()>before:hi=mid
                    else:lo=mid
                post=(lo+hi)/2;newq=target[:30]*post/last
                fee=.001*float(np.abs((newq-q)*last).sum());cash=float(cash-(newq-q)@last-fee);q=newq
                if cash< -1e-7:raise ValueError('현금 음수')
                cash=max(0.,cash)
            observe(closes[j],close_times[j])
    return np.asarray(targets),np.asarray(states),records

def objective(weights,returns,prices,detach_before=False):
    prev=torch.cat((torch.zeros_like(weights[:1,:30]),weights[:-1,:30]),0)
    cash=torch.cat((torch.ones_like(weights[:1,30:]),weights[:-1,30:]),0)
    relative=torch.ones_like(prices);relative[1:]=prices[1:]/prices[:-1]
    marked=prev*relative;before=marked/(cash+marked.sum(-1,keepdim=True)).clamp(min=1e-6)
    # 비용용 이전 목표 경로만 비교한다. 같은 출력의 순방향 값은 유지한다.
    if detach_before:before=before.detach()
    turnover=(weights[:,:30]-before).abs().sum(-1)
    net=(weights[:,:30]*returns).sum(-1)-.001*turnover
    return -(net.mean()-2.5*net.var(unbiased=False)-.001*turnover.mean())*10000.,net
