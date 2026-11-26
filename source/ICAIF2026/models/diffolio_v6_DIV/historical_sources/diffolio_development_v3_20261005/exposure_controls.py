"""2024 F1P1 controls match its exact P1 exposure, not just P0 exposure."""
import json
from common import H,read,write,now,sha
from study import SEEDS,load_rows,add_row,replay,summarize

def main():
    if not (H/'exposure_control_registration.json').exists():
        write('exposure_control_registration.json',{'utc':now().isoformat(),'year':2024,'seeds':SEEDS,'accounts_max':2,'fits':0,'origins':0,'reason':'First2024 F1 result shows P1 multiday exposure differs from P0; match P1 stock-exposure path too to separate selection/concentration from lower exposure. Diagnostic only, no change to freeze rule or2025 policy.','timing':'Before2025 financial results','source':sha(__file__)})
    assert read('exposure_control_registration.json')['source']==sha(__file__)
    rows=load_rows();days=read('evaluation_windows.json')['2024_annual']
    for seed in SEEDS:
        path=json.loads((H/'accounts'/f'F1_P1_{seed}_2024_annual'/'target_path.json').read_text())
        add_row(rows,replay('F1EQ','P1',seed,2024,'annual',days,weights=path,control='matched'))
    summarize();print('P1_EXACT_EXPOSURE_CONTROLS_DONE',flush=True)
if __name__=='__main__':main()
