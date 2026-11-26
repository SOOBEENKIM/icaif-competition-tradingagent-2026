"""Read the original submission receipt; never upload or change the agent."""
import argparse, getpass, hashlib, json, os, sys
from pathlib import Path
import numpy as np

BASE=Path(__file__).resolve().parent
sys.path.insert(0,str(BASE/'agent'))
from prepare_manual import ReadOnlySession
from kit.original_client import load_profile, write_private_json, AutomationError
from kit.contracts import dumps_json
from account_adapter import decode
from base_optimizer import SYMBOLS

FIELDS={'status','round_id','validation_status','selection_status','execution_status',
        'platform_submission_id','submitted_at','uploaded_at','received_at','execution_time'}

def status_fields(value, prefix=''):
    result={}
    if isinstance(value,dict):
        for key,item in value.items():
            path=prefix+'.'+key if prefix else key
            if key in FIELDS and isinstance(item,(str,int,float,bool,type(None))):result[path]=item
            elif isinstance(item,dict):result.update(status_fields(item,path))
            elif isinstance(item,list):
                for index,entry in enumerate(item):
                    if isinstance(entry,dict):result.update(status_fields(entry,f'{path}[{index}]'))
    return result

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--submission-id',type=int,required=True)
    parser.add_argument('--round-id',default='validation-2026-10-08-r1')
    parser.add_argument('--account',action='store_true',help='Also read official cash and share quantities; never upload.')
    args=parser.parse_args()
    phase=args.round_id.split('-')[0]
    if phase not in ('validation','official'):raise AutomationError('Invalid round phase.')
    private=BASE/'agent'/'manual_private'
    file=private/phase/'rounds'/args.round_id/'decision.json'
    if not file.is_file():raise AutomationError('Original local decision file is missing; do not create another submission.')
    token=os.environ.get('CODABENCH_TOKEN') or getpass.getpass('Homepage personal API token (hidden): ').strip()
    profile=load_profile(BASE/'agent'/'profile99-production.json')
    expected=dict(sha256=hashlib.sha256(file.read_bytes()).hexdigest(),phase_id=profile.phases[phase],file_name='decision.json')
    with ReadOnlySession(profile=profile,token=token,checkpoint=private/'read_only_checkpoint.json',
                         credentials=private/'team_credentials.json',result_timeout=20) as client:
        result=client.fetch(args.submission_id,expected=expected)
        write_private_json(private/f'submission_{args.submission_id}_result.json',result)
        print(dumps_json(dict(source='verified_submission_receipt',exact_uploaded_file_hash_verified=True,
                              fields=status_fields(result),uploads=0)),flush=True)
        own_round=client.round(args.round_id)
        write_private_json(private/f'{args.round_id}_server_round.json',own_round)
        print(dumps_json(dict(source='current_server_round',fields=status_fields(own_round),uploads=0)),flush=True)
        if args.account:
            portfolio=client.portfolio(phase)
            _,account=decode(portfolio,SYMBOLS,np.ones(len(SYMBOLS)))
            quantities={s:q for s,q in zip(SYMBOLS,account['shares']) if q>0}
            summary=dict(source='current_official_account',phase=phase,cash=account['cash'],
                         reported_nav=account['reported_nav'],nonzero_holdings=len(quantities),
                         nonzero_shares=quantities,uploads=0)
            write_private_json(private/f'submission_{args.submission_id}_account_summary.json',summary)
            print(dumps_json(summary),flush=True)

if __name__=='__main__':
    try:main()
    except (AutomationError,KeyboardInterrupt) as error:
        print('Stopped:',str(error) or 'Cancelled','; no upload was attempted.');raise SystemExit(2)
    except Exception:
        print('Read-only result query failed. Keep the original submission; no upload was attempted.');raise SystemExit(2)
