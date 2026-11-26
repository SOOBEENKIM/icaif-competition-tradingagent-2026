"""Fixed2025 annual equal-stock control with exactly F1P1 total exposure."""
import argparse,json
from common import H,read,write,sha,now
from study import SEEDS,load_rows,add_row,replay,summarize

def registration():
    if not (H/'exposure_followup_registration.json').exists():
        write('exposure_followup_registration.json',{'utc':now().isoformat(),'before2025results':True,'year':2025,'accounts_max':2,'new_fit_or_origin':0,'source':sha(__file__),'purpose':'Annual F1P1 exact total-stock-exposure equal-weight control. Diagnose asset allocation contribution separately from cash timing; no policy selection or2025 adjustment.','total_v3_expected_accounts_including_restart_attempt':94})

def main():
    registration();assert read('exposure_followup_registration.json')['source']==sha(__file__);rows=load_rows();days=read('evaluation_windows.json')['2025_annual']
    for seed in SEEDS:
        path=json.loads((H/'accounts'/f'F1_P1_{seed}_2025_annual'/'target_path.json').read_text())
        add_row(rows,replay('F1EQ','P1',seed,2025,'annual',days,weights=path,control='matched'))
    summarize();print('2025_EXACT_EXPOSURE_DIAGNOSTIC_DONE',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['register','run']);a=p.parse_args();registration() if a.stage=='register' else main()
