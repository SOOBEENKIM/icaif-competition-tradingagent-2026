"""Isolate the reviewed upstream fee calculation; no model training or trading."""
import ast
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

source = Path(__file__).parent / "DeepAries/exp/exp_DeepAries.py"
tree = ast.parse(source.read_text())
environment = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "TradingEnvironment")
namespace = {"np": np, "torch": SimpleNamespace(Tensor=type("UnusedTensor", (), {}))}
exec(compile(ast.Module(body=[environment], type_ignores=[]), str(source), "exec"), namespace)
args = SimpleNamespace(seq_len=20, fee_rate=0.001, complex_fee=False, num_stocks=2, total_stocks=2)
env = namespace["TradingEnvironment"](args)
env.step(np.array([1., 0.]), np.zeros(2))
after_initial_buy = env.portfolio_value
env.step(np.array([0., 1.]), np.zeros(2))
after_rotation = env.portfolio_value
result = {
    "upstream_commit": "634f559cf4603eeb2ba7509e31319d076b21c16c",
    "zero_price_return": True,
    "initial_purchase_cost_fraction_upstream": 1 - after_initial_buy,
    "stock_a_to_b_cost_fraction_upstream": 1 - after_rotation / after_initial_buy,
    "initial_purchase_nominal_cost_fraction_competition": 0.001,
    "stock_a_to_b_nominal_cost_fraction_competition": 0.002,
    "note": "Competition figures are fee rates times nominal buy/sell amounts; final targets depend on cash/fee execution semantics. Two assets only isolate accounting, not competition-valid allocations."
}
assert after_initial_buy == 1.0
assert np.isclose(1 - after_rotation / after_initial_buy, 0.001)
print(json.dumps(result, indent=2))
