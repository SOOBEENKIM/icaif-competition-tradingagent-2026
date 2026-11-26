"""Read-only official round and account query; independent of the trading runner."""
import argparse
import datetime as dt
import json
import sys
import uuid
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import official_runner as runner


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--round-id', required=True)
    parser.add_argument('--account', action='store_true')
    args = parser.parse_args()
    if not args.round_id.startswith('official-'):
        parser.error('Use an official round ID.')
    config = json.loads((ROOT.parents[1] / 'DeepAries_본대회준비_20261010/private/runtime_secrets.json').read_text())
    # Separate checkpoints permit a query while the production watcher is running.
    checkpoint = ROOT / 'private/read_only_queries' / (str(uuid.uuid4()) + '.json')
    with runner.OfficialSession(
        profile=runner.load_profile(ROOT / 'agent/profile99-production.json'),
        token=config['CODABENCH_TOKEN'], credentials=runner.CREDENTIALS,
        checkpoint=checkpoint, timeout=15, result_timeout=30,
        uploads_enabled=False,
    ) as session:
        own = session.round(args.round_id)
        row = own['round']
        fields = {key: row.get(key) for key in ('id', 'status', 'deadline', 'execution_time')}
        for key in ('deadline', 'execution_time'):
            if fields[key]:
                fields[key + '_kst'] = runner.timestamp(fields[key]).astimezone(ZoneInfo('Asia/Seoul')).isoformat()
        decisions = [
            {key: decision.get(key) for key in (
                'round_id', 'platform_submission_id', 'status', 'validation_status',
                'selection_status', 'execution_status',
            )} for decision in own.get('decisions', [])
        ]
        result = dict(
            source='fresh_official_round',
            checked_at_kst=dt.datetime.now(ZoneInfo('Asia/Seoul')).isoformat(),
            round=fields, decisions=decisions,
        )
        if args.account:
            _, account = runner.decode(session.portfolio('official'), runner.SYMBOLS, runner.np.ones(30))
            shares = {symbol: value for symbol, value in zip(runner.SYMBOLS, account['shares']) if value > 0}
            result['current_official_account'] = dict(
                cash=account['cash'], reported_nav=account['reported_nav'],
                nonzero_holdings=len(shares), nonzero_shares=shares,
            )
        result['uploads'] = session.mutations
        print(runner.dumps_json(result), flush=True)


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print(json.dumps(dict(status='READ_ONLY_QUERY_CANCELLED', uploads=0)))
    except Exception as error:
        # Never print request URLs, configuration, response bodies or tokens.
        print(json.dumps(dict(status='READ_ONLY_QUERY_FAILED', error_type=type(error).__name__, uploads=0)))
        sys.exit(2)
