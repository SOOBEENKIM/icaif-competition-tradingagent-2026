"""배분의 의미·가능한 행동은 유지하고 숫자 앞에 항목명을 제공하는 비교 구현."""
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent/'20261012_grpo_agent_v2'
sys.path.insert(0, str(PARENT))
from policy import Policy, categorical_logprobs, action_text as original_action_text


def action_text(bundle, state, route):
    text = original_action_text(bundle, state, route)
    return text.replace('답은 숫자만 순서대로:', '각 항목명 뒤에 해당 숫자 한 자리만 작성한다:')


class FieldPolicy(Policy):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        names = ['행동(0=보유유지,1=새비중거래): ', '\n주식총비중(0~8=0~80%,9=95%): ']
        names.extend(f'\n종목{i:02d} 배분점수: ' for i in range(30))
        self.headers = [torch.tensor(self.tokenizer.encode(s, add_special_tokens=False),
                                      device='cuda', dtype=torch.long) for s in names]

    @torch.no_grad()
    def rollout(self, route_text, action_builder, group=4, greedy=False):
        self.model.eval()
        route_probs = self.route_logps([route_text])[0]
        routes = route_probs.argmax().expand(group) if greedy else torch.multinomial(route_probs.exp(), group, replacement=True)
        texts = [action_builder(int(r)) for r in routes]
        x = self.inputs(texts)
        head = self.headers[0][None].expand(group, -1)
        ids = torch.cat([x.input_ids, head], dim=1)
        attn = torch.cat([x.attention_mask, torch.ones_like(head)], dim=1)
        output = self.model(input_ids=ids, attention_mask=attn, position_ids=(attn.cumsum(-1)-1).clamp_min(0),
                            use_cache=True, logits_to_keep=1)
        past = output.past_key_values
        logits = output.logits[:, -1, self.digits]
        codes = torch.zeros((group,32), dtype=torch.long, device='cuda')
        logps = torch.zeros((group,32), device='cuda')
        mask = torch.zeros((group,32), dtype=torch.bool, device='cuda')
        active = torch.ones(group,dtype=torch.bool,device='cuda')
        for step in range(32):
            lp = categorical_logprobs(logits, 2 if step == 0 else 10)
            choice = lp.argmax(-1) if greedy else torch.multinomial(lp.exp(),1).squeeze(-1)
            choice = torch.where(active, choice, torch.zeros_like(choice))
            codes[:,step]=choice
            logps[:,step]=lp.gather(1,choice[:,None]).squeeze(1)
            mask[:,step]=active
            if step==0: active=choice==1
            if step==31 or not active.any(): break
            suffix = torch.cat([self.digits[choice][:,None], self.headers[step+1][None].expand(group,-1)],dim=1)
            attn = torch.cat([attn,torch.ones_like(suffix)],dim=1)
            positions = (attn.cumsum(-1)-1).clamp_min(0)[:,-suffix.shape[1]:]
            output=self.model(input_ids=suffix,attention_mask=attn,position_ids=positions,
                              past_key_values=past,use_cache=True,logits_to_keep=1)
            past=output.past_key_values
            logits=output.logits[:,-1,self.digits]
        return {'routes':routes.cpu().tolist(),'route_old_logps':route_probs[routes].cpu().tolist(),
                'route_sampling_logprobs':route_probs.cpu().tolist(),'texts':texts,'codes':codes.cpu().tolist(),
                'old_logps':logps.cpu().tolist(),'mask':mask.cpu().tolist()}

    def action_distributions(self,texts,codes):
        x=self.inputs(texts)
        digits=self.digits[torch.tensor(codes,dtype=torch.long,device='cuda')]
        parts=[];positions=[];length=x.input_ids.shape[1]
        for i,header in enumerate(self.headers):
            parts.append(header[None].expand(len(texts),-1))
            length += len(header)
            positions.append(length-1)
            if i<31:
                parts.append(digits[:,i:i+1]);length+=1
        suffix=torch.cat(parts,dim=1)
        attention=torch.cat([x.attention_mask,torch.ones_like(suffix)],dim=1)
        logits=self.model(input_ids=torch.cat([x.input_ids,suffix],dim=1),attention_mask=attention,
            position_ids=(attention.cumsum(-1)-1).clamp_min(0),use_cache=False,
            logits_to_keep=torch.tensor(positions,device='cuda')).logits[:,:,self.digits].float()
        regular=categorical_logprobs(logits,10)
        first=categorical_logprobs(logits[:,0,:],2)
        first=torch.cat([first,torch.full((len(texts),8),-1e9,device='cuda')],dim=-1)
        return torch.cat([first[:,None,:],regular[:,1:,:]],dim=1)
