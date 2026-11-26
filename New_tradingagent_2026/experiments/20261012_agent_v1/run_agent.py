"""유한한 자료 준비·배분 정책 학습·대회 일정 평가 작업."""
import argparse
import contextlib
import fcntl
import json
import os
import time
import traceback
import numpy as np
import torch
from experiment_core import *
from local_agent import LocalModel, TradingAgent, routing_prompt, action_prompt

def prepare_training():
    data, model = Data(), LocalModel()
    cases = json.loads((HERE/'training_observations.json').read_text())
    records = []
    for i, case in enumerate(cases):
        r = case['round']
        row = data.row(r['round_id'])
        observed = data.observed_prices(row)
        state_kind = case['initial_state']
        weights = np.zeros(30) if state_kind==0 else data.candidates(row)[4 if state_kind==1 else 3]
        cash, shares = (1-weights.sum())*1e6, weights*1e6/observed
        row, candidates, state = data.observation(r, cash, shares)
        route, route_probs = model.choose(routing_prompt(state, BASE_POLICY), 4)
        tool_text, evidence = data.tools(r, row, route)
        prompt = action_prompt(state, tool_text, candidates, BASE_POLICY)
        # 미래 가격은 이 보상 계산에서만 사용하고 LLM 입력 문자열에는 넣지 않습니다.
        rewards = []
        px = np.asarray(r['prices'])
        before = cash+shares@px
        for w in candidates:
            c, q, gross, fee = (cash, shares.copy(), 0., 0.) if w is None else fill(cash, shares, px, w)
            navs = [before] + [float(c+q@np.asarray(f['prices'])) for f in case['future']]
            peak = np.maximum.accumulate(navs)
            mdd = float(np.max(1-np.asarray(navs)/peak))
            rewards.append(float(np.log(navs[-1]/before) - .5*mdd - .0005*gross/before))
        with torch.inference_mode():
            logits = model.logits(prompt).cpu().tolist()
        records.append({'round_id': r['round_id'], 'cutoff': r['deadline'], 'label_end': case['future'][-1]['execution_time'],
                        'route': route, 'route_probabilities': route_probs, 'evidence': evidence, 'prompt': prompt,
                        'rewards': rewards, 'reference_logits': logits, 'initial_state': state_kind})
        print(json.dumps({'stage': '훈련 관측 준비', 'completed': i+1, 'total': len(cases)}, ensure_ascii=False), flush=True)
    save(HERE/'training_prompts.json', records)
    save(HERE/'training_prompt_manifest.json', {'sha256': sha(HERE/'training_prompts.json'), 'count': len(records),
          'status': '미래 보상과 과거 입력을 구분한 학습 자료 준비 완료'})

def train(seed):
    from peft import LoraConfig, get_peft_model
    started = time.monotonic()
    torch.manual_seed(seed)
    np.random.seed(seed)
    local = LocalModel()
    local.model = get_peft_model(local.model, LoraConfig(r=8, lora_alpha=16, target_modules=['q_proj', 'v_proj'],
                        lora_dropout=0., bias='none', task_type='CAUSAL_LM'))
    local.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    local.model.enable_input_require_grads()
    local.model.train()
    params = [p for p in local.model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=2e-5)
    records = json.loads((HERE/'training_prompts_eligible.json').read_text())
    order = np.random.default_rng(seed).permutation(len(records))
    history = []
    folder = HERE/'models'/f'B_seed{seed}'
    folder.mkdir(parents=True, exist_ok=True)
    for step, idx in enumerate(order):
        rec = records[int(idx)]
        assert rec['label_end'] < '2024-01-01'
        optimizer.zero_grad(set_to_none=True)
        logits = local.logits(rec['prompt'])
        probs, logprobs = logits.softmax(-1), logits.log_softmax(-1)
        reference = torch.tensor(rec['reference_logits'], device='cuda').log_softmax(-1)
        reward = torch.tensor(rec['rewards'], device='cuda')
        advantage = (reward-reward.mean())/reward.std(unbiased=False).clamp_min(1e-5)
        kl = (probs*(logprobs-reference)).sum()
        loss = -(probs*advantage).sum()+.02*kl
        if not torch.isfinite(loss):
            raise ValueError('학습 손실 비유한값')
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(params, 1.)
        optimizer.step()
        item = {'step': step+1, 'round_id': rec['round_id'], 'loss': float(loss.detach()), 'kl': float(kl.detach()),
                'gradient_norm': float(norm), 'elapsed_seconds': time.monotonic()-started}
        history.append(item)
        with (folder/'history.jsonl').open('a') as f:
            f.write(json.dumps(item, ensure_ascii=False)+'\n')
        if (step+1)%8==0:
            print(json.dumps({'stage': 'LoRA 배분 정책 학습', 'seed': seed, **item}, ensure_ascii=False), flush=True)
    local.model.save_pretrained(folder, safe_serialization=True)
    save(folder/'training_result.json', {'status': '완료', 'seed': seed, 'steps': len(history), 'epochs': 1,
          'trainable_parameters': sum(p.numel() for p in params), 'elapsed_seconds': time.monotonic()-started,
          'max_allocated_bytes': torch.cuda.max_memory_allocated(), 'training_input_sha256': sha(HERE/'training_prompts_eligible.json'),
          'adapter_sha256': sha(folder/'adapter_model.safetensors')})
    print(json.dumps({'status': '학습 완료', 'seed': seed, 'steps': len(history)}, ensure_ascii=False), flush=True)

def run_evaluation(arm, period, seed):
    folder = HERE/'results'/period/(f'B_seed{seed}' if arm=='B' else arm)
    if (folder/'summary.json').exists():
        raise ValueError('완성된 평가를 덮어쓰지 않습니다.')
    adapter = str(HERE/'models'/f'B_seed{seed}') if arm=='B' else None
    data, model = Data(), LocalModel(adapter)
    agent = TradingAgent(data, model, evolve=(arm=='C'))
    schedule = data.schedule(period)
    folder.mkdir(parents=True, exist_ok=True)
    def decide(r, cash, shares, ledger):
        w, detail = agent.decide(r, cash, shares, ledger)
        with (folder/'decisions.jsonl').open('a') as f:
            f.write(json.dumps({'round_id': r['round_id'], 'selected_action': detail['selected_action'],
                                'route': detail['route'], 'seconds': detail['elapsed_seconds']}, ensure_ascii=False)+'\n')
        if (len(ledger)+1)%10==0:
            print(json.dumps({'stage': '평가', 'arm': arm, 'period': period, 'completed': len(ledger)+1,
                              'total': len(schedule)}, ensure_ascii=False), flush=True)
        return w, detail
    result = replay(schedule, decide)
    result['summary'].update({'arm': arm, 'seed': seed if arm=='B' else None, 'period': period,
         'llm_decisions': len(schedule), 'prompt_updates': len(agent.updates), 'model': 'Qwen/Qwen3-4B',
         'max_allocated_bytes': torch.cuda.max_memory_allocated()})
    result['policy_updates'] = agent.updates
    save_replay(folder, result)
    print(json.dumps(result['summary'], ensure_ascii=False), flush=True)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['prepare-training', 'train', 'evaluate'])
    parser.add_argument('--seed', type=int, default=17)
    parser.add_argument('--arm', choices=['A', 'B', 'C'], default='A')
    parser.add_argument('--period', choices=['development_2024', 'legacy_2026'], default='development_2024')
    args = parser.parse_args()
    # 같은 새 연구의 작업끼리 물리 GPU를 중복 점유하지 않습니다.
    gpu = os.environ.get('CUDA_VISIBLE_DEVICES', '')
    if gpu not in {'0', '1', '2', '3'}:
        raise ValueError('작업마다 물리 GPU 하나를 지정해야 합니다.')
    with (HERE/f'gpu_{gpu}.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.mode=='prepare-training':
            prepare_training()
        elif args.mode=='train':
            train(args.seed)
        else:
            run_evaluation(args.arm, args.period, args.seed)

if __name__=='__main__':
    main()
