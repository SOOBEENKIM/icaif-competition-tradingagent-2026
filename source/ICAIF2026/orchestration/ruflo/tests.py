"""Adapter fault tests. Synthetic fixtures verify orchestration, not trading."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import tempfile
import hashlib
import sys
import threading
import time
import unittest
from unittest.mock import patch
import experiment_executor as ee
import orchestrator as orch
from policy import validate,plan,within
from worker import digest,codex_argv

def spec(identifier='fixture',count=2):
    return {'id':identifier,'reasons':['ablation_analysis'],'max_workers':2,'max_elapsed_seconds':20,
        'tasks':[{'id':'job'+str(i),'role':'analyst','description':'Synthetic scheduler test only','timeout_seconds':10} for i in range(count)]}

def evidence(task,work):
    Path(work,'proposal').mkdir(parents=True,exist_ok=True)
    return {'executor':'test-fixture','input_digest':'fixture','result':{'status':'completed','summary':'synthetic',
        'findings':[],'sources':[],'decision':'not_applicable','reviewed_artifact_digest':''}}

class Backend:
    instances=[]
    def __init__(self,*a):self.calls=[];self.closed=False;self.__class__.instances.append(self)
    def call(self,name,args):
        self.calls.append((name,args))
        return {'swarmId':'s','agentId':args.get('agentId','a'),'taskId':'t'+str(len(self.calls))}
    def close(self):self.closed=True

class AdapterTests(unittest.TestCase):
    def setUp(self):self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name)
    def tearDown(self):self.temp.cleanup()
    def run_fixture(self,s,worker=None,**kw):
        def default(t,p,w,d):return evidence(t,w)
        return orch.run(s,self.root,self.root,worker=worker or default,
            activity_report={'known':True,'busy':False},**kw)
    def test_roles_and_adaptive_bounds(self):
        self.assertEqual(plan(spec(),4)['max_workers'],1)
        self.assertEqual(plan(spec(count=3),32)['max_workers'],2)
        s=spec(count=3);s['max_workers']=3
        self.assertEqual(plan(s,32)['max_workers'],3)
        self.assertEqual(plan(s,32,True)['experiment_slots'],0)
    def test_simple_task_avoids_ruflo(self):
        self.assertFalse(plan(spec(count=1))['use_ruflo'])
    def test_cycle_rejected(self):
        s=spec();s['tasks'][0]['depends_on']=['job1'];s['tasks'][1]['depends_on']=['job0']
        with self.assertRaises(ValueError):validate(s)
    def test_duplicate_id_rejected(self):
        s=spec();s['tasks'][1]['id']='job0'
        with self.assertRaises(ValueError):validate(s)
    def test_negative_budget_rejected(self):
        s=spec();s['max_elapsed_seconds']=-1
        with self.assertRaises(ValueError):validate(s)
    def test_stress_tuning_rejected(self):
        s=spec();s['uses_stress_for_tuning']=True
        with self.assertRaises(ValueError):validate(s)
    def test_escape_rejected(self):
        with self.assertRaises(ValueError):within(self.root/'../escape',self.root)
    def test_symlink_artifact_rejected(self):
        (self.root/'link').symlink_to('/etc/hosts')
        with self.assertRaises(ValueError):digest(self.root)
    def test_real_cli_configuration(self):
        args=codex_argv('codex',self.root,'schema','out','reviewer')
        self.assertIn('--ignore-user-config',args);self.assertIn('--ephemeral',args)
        self.assertEqual(args[args.index('--sandbox')+1],'read-only')
        self.assertNotIn('--model',args);self.assertNotIn('--dangerously-bypass-approvals-and-sandbox',args)
    def test_durable_claim_no_duplicate(self):
        st=orch.Store(self.root,spec());st.claim('job0')
        with self.assertRaises(ValueError):st.claim('job0')
    def test_changed_spec_same_id_rejected(self):
        orch.Store(self.root,spec());s=spec();s['tasks'][0]['description']='changed'
        with self.assertRaises(ValueError):orch.Store(self.root,s)
    def test_restart_does_not_replay_completed(self):
        calls=[]
        def worker(t,p,w,d):calls.append(t['id']);return evidence(t,w)
        r=self.run_fixture(spec(),worker,force_fallback=True)
        again=self.run_fixture(spec(),worker,force_fallback=True)
        self.assertEqual(len(calls),2);self.assertTrue(again['cached_no_replay'])
        self.assertEqual(r['actual_executor_attempts'],2)
    def test_interrupted_work_is_reconciled(self):
        s=spec();st=orch.Store(self.root/'runs'/s['id'],s);st.claim('job0')
        r=self.run_fixture(s,force_fallback=True)
        self.assertEqual(r['status'],'RECONCILIATION_REQUIRED')
    def test_failure_blocks_dependent_and_is_not_replayed(self):
        s=spec();s['tasks'][1]['depends_on']=['job0'];calls=[]
        def worker(t,p,w,d):calls.append(t['id']);raise RuntimeError('fixture failure')
        r=self.run_fixture(s,worker,force_fallback=True)
        self.assertEqual(r['jobs']['job1']['status'],'BLOCKED')
        self.run_fixture(s,worker,force_fallback=True);self.assertEqual(calls,['job0'])
    def test_parallel_independent_jobs_then_dependency(self):
        s=spec(count=3);s['tasks'][2]['depends_on']=['job0','job1'];events={};lock=threading.Lock()
        def worker(t,p,w,d):
            with lock:events[t['id']]=[time.monotonic(),None]
            time.sleep(.08)
            with lock:events[t['id']][1]=time.monotonic()
            return evidence(t,w)
        with patch.object(orch,'Ruflo',Backend):r=self.run_fixture(s,worker)
        self.assertEqual(r['status'],'BUNDLE_COMPLETED')
        self.assertLess(events['job1'][0],events['job0'][1])
        self.assertGreaterEqual(events['job2'][0],max(events['job0'][1],events['job1'][1]))
    def test_runtime_backend_failure_degrades_to_serial(self):
        class Broken(Backend):
            def call(self,n,a):
                if n=='task_update':raise orch.RufloUnavailable('injected transport failure')
                return super().call(n,a)
        active=0;peak=0;lock=threading.Lock()
        def worker(t,p,w,d):
            nonlocal active,peak
            with lock:active+=1;peak=max(peak,active)
            time.sleep(.03)
            with lock:active-=1
            return evidence(t,w)
        with patch.object(orch,'Ruflo',Broken):r=self.run_fixture(spec(count=3),worker)
        self.assertEqual(peak,1);self.assertEqual(len(r['backend_failures']),1)
        self.assertEqual(r['actual_executor_attempts'],3)
    def test_bundle_director_lock(self):
        import fcntl
        p=self.root/'runs/fixture/director.lock';p.parent.mkdir(parents=True)
        with p.open('a+') as f:
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
            with self.assertRaises(RuntimeError):self.run_fixture(spec(),force_fallback=True)
    def test_independent_exact_review(self):
        ev={'review_target_digest':'target','input_digest':'packet','result':{'status':'completed','decision':'approve','reviewed_artifact_digest':'packet'}}
        row={'id':'review','role':'reviewer','status':'COMPLETED','result':json.dumps(ev)}
        self.assertTrue(orch.approval('target',row,'writer'))
        self.assertFalse(orch.approval('changed',row,'writer'))
        self.assertFalse(orch.approval('target',row,'review'))
    def test_unknown_activity_defers_compute(self):
        with patch.object(ee,'activity',return_value={'known':False,'busy':True}):
            r=ee.execute_registered({'role':'experiment'},self.root,self.root,self.root,{})
        self.assertFalse(r['driver_launched']);self.assertEqual(r['result']['status'],'blocked')
    def test_active_legacy_defers_compute(self):
        with patch.object(ee,'activity',return_value={'known':True,'busy':True}):
            r=ee.execute_registered({'role':'experiment'},self.root,self.root,self.root,{})
        self.assertFalse(r['driver_launched'])
    def test_one_compute_lease(self):
        with ee.lease(self.root):
            with self.assertRaises(RuntimeError):
                with ee.lease(self.root):pass
    def test_missing_director_handoff_rejected(self):
        (self.root/'request.json').write_text('{}')
        with self.assertRaises(ValueError):ee.prepare_request({'registration_file':'request.json'},self.root,self.root,self.root,{})
    def prepare_driver_fixture(self):
        cycle=self.root/'experiments/ruflo_candidates/synthetic';cycle.mkdir(parents=True)
        proposal=self.root/'workers/writer/export/proposal';proposal.mkdir(parents=True)
        limits={'account_attempts':0,'fits':0,'fit_seconds':0,'elapsed_seconds':10}
        prereg=cycle/'hypothesis.json';prereg.write_text(json.dumps({'sidecar_budget_contract':'existing_guard_v1','limits':limits}))
        code="import json,pathlib\np=pathlib.Path(__file__).parent\n(p/'sidecar_scientific_ledger.json').write_text(json.dumps({'calls':[]}))\n(p/'sidecar_completion.json').write_text(json.dumps({'status':'COMPLETED_VALIDATED','limits':"+repr(limits)+",'actual_account_attempts':0,'actual_fits':0}))\n"
        driver=cycle/'driver.py';driver.write_text(code);(proposal/'driver.py').write_text(code)
        python=self.root/'.venv/bin/python';python.parent.mkdir(parents=True);python.symlink_to(sys.executable)
        req={'director':'dot','compute_handoff':'exclusive_sidecar_compute','author_job':'writer','reviewer_job':'review',
            'reviewed_request_name':'request.json','reviewed_driver_name':'driver.py','cycle_directory':str(cycle.relative_to(self.root)),
            'existing_budget_guard':True,'limits':limits,'preregistration_file':str(prereg.relative_to(self.root)),
            'preregistration_sha256':ee.sha(prereg),'driver_file':str(driver.relative_to(self.root)),
            'driver_sha256':ee.sha(driver),'arguments':[],'python':'.venv/bin/python','resource':'cpu'}
        request=cycle/'request.json';request.write_text(json.dumps(req));(proposal/'request.json').write_bytes(request.read_bytes())
        ev={'review_target_digest':digest(proposal.parent),'input_digest':'fixture','result':{'status':'completed','decision':'approve','reviewed_artifact_digest':'fixture'}}
        row={'id':'review','role':'reviewer','status':'COMPLETED','result':json.dumps(ev)}
        return {'registration_file':str(request.relative_to(self.root)),'timeout_seconds':10}, {'review':row},cycle
    def test_registered_cpu_driver_and_no_replay(self):
        task,rows,cycle=self.prepare_driver_fixture()
        with patch.object(ee,'activity',return_value={'known':True,'busy':False}):
            result=ee.execute_registered(task,self.root,self.root,self.root,rows)
            self.assertTrue(result['driver_launched']);self.assertEqual(result['completion']['actual_fits'],0)
            with self.assertRaises(ValueError):ee.execute_registered(task,self.root,self.root,self.root,rows)
    def test_changed_reviewed_driver_blocks_launch(self):
        task,rows,cycle=self.prepare_driver_fixture();(cycle/'driver.py').write_text('print("changed")')
        with self.assertRaises(ValueError):ee.prepare_request(task,self.root,self.root,self.root,rows)
    def test_changed_request_after_review_blocks_launch(self):
        task,rows,cycle=self.prepare_driver_fixture();request=cycle/'request.json';r=json.loads(request.read_text());r['arguments']=['--different'];request.write_text(json.dumps(r))
        with self.assertRaises(ValueError):ee.prepare_request(task,self.root,self.root,self.root,rows)

if __name__=='__main__':
    suite=unittest.defaultTestLoader.loadTestsFromTestCase(AdapterTests)
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    Path('verification_unit.json').write_text(json.dumps({'tests':result.testsRun,'failures':len(result.failures),
        'errors':len(result.errors),'synthetic_only':True,'real_market_experiments':0},indent=2))
    raise SystemExit(not result.wasSuccessful())
