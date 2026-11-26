# -*- coding: utf-8 -*-
"""원본 작은 포트폴리오 신경망의 구조와 효용식. 외부 자료·기존 체크포인트를 사용하지 않는다."""
import os
import numpy as np
import torch

CAP=.30
GAMMA=5.
TURNOVER_REGULARIZATION=float(os.environ.get('TRADING_TURNOVER_REGULARIZATION','0'))
if TURNOVER_REGULARIZATION not in (0.,.001):
    raise ValueError('회전율 정규화 계수는 사전등록한 0 또는 0.001이어야 합니다.')

class DirectPortfolio(torch.nn.Module):
    def __init__(self,features):
        super().__init__()
        self.stock=torch.nn.Sequential(torch.nn.Linear(features,64),torch.nn.Tanh(),torch.nn.Linear(64,32),torch.nn.Tanh(),torch.nn.Linear(32,1))
        self.cash=torch.nn.Sequential(torch.nn.Linear(features,32),torch.nn.Tanh(),torch.nn.Linear(32,1))
        torch.nn.init.zeros_(self.stock[-1].weight);torch.nn.init.zeros_(self.stock[-1].bias)
        torch.nn.init.zeros_(self.cash[-1].weight);torch.nn.init.zeros_(self.cash[-1].bias)
    def forward(self,x):
        scores=torch.cat([self.stock(x).squeeze(-1),self.cash(x.mean(1))],dim=-1)
        w=torch.softmax(scores,dim=-1);stocks=w[...,:30].clamp(max=CAP)
        return torch.cat([stocks,(1-stocks.sum(-1,keepdim=True)).clamp(min=0)],dim=-1)


def sanitize(targets):
    stocks=np.asarray(targets,dtype='float64')[:,:30]
    if not np.isfinite(stocks).all() or (stocks < -1e-7).any():raise ValueError('비중에 비유한 값 또는 음수가 있습니다.')
    stocks=np.clip(stocks,0,CAP);stocks/=np.maximum(1,stocks.sum(1,keepdims=True))
    return np.c_[stocks,1-stocks.sum(1)]


def objective(weights,returns,prices,penalty):
    prev=torch.cat([torch.zeros_like(weights[:1,:30]),weights[:-1,:30]],dim=0)
    cash=torch.cat([torch.ones_like(weights[:1,30:]),weights[:-1,30:]],dim=0)
    rel=torch.ones_like(prices);rel[1:]=prices[1:]/prices[:-1]
    marked=prev*rel;before=marked/(cash+marked.sum(-1,keepdim=True)).clamp(min=1e-6)
    turnover=(weights[:,:30]-before).abs().sum(-1)
    net=(weights[:,:30]*returns).sum(-1)-penalty*turnover
    # 정확 수수료와 순수익은 유지하며 효용에만 사전등록한 회전율 정규화를 추가한다.
    utility=net.mean()-.5*GAMMA*net.var(unbiased=False)-TURNOVER_REGULARIZATION*turnover.mean()
    return -utility*10000.,net,turnover
