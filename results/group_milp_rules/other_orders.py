"""Reproduce the W=4 comparison on the other three orders after run.py."""

from run import (
    OUT,
    CheckedModel,
    rolling,
    load_config,
    make_stowage_env,
    execute_plan,
    check_plan,
    Pool,
    csv,
    json,
    np,
)

ORDERS = ("layer-side", "column", "column-side")


def solve_case(item):
    order, seed, optimum = item
    cfg = load_config("scenario_s2_rules.yaml")["environment"]
    cfg["cargo"]["sequencer"] = order
    env = make_stowage_env(cfg)
    env.reset(seed=seed)
    assert env.rules is not None and env.inst.horizon == 45
    model = CheckedModel(
        env.inst,
        mass_t=env.mass_t,
        needs_power=env.needs_power,
        powered=env.powered,
        limit_t=env.limit_t,
        rules=env.rules,
    )
    plan = rolling(model, env.inst.horizon, 4)
    value = execute_plan(env, env.inst, plan)["total_shifters"]
    check_plan(env, plan)
    if value != model.last_cost or value < optimum:
        raise RuntimeError(f"Mismatch at {order} {seed}: {value} vs {optimum}")
    return dict(case=seed, sequencer=order, w4=int(value), optimum=optimum)


def main():
    report = json.loads((OUT.parent / "sequencers/summary.json").read_text())["sequencers"]
    opts = {}
    with (OUT.parent / "sequencers/cases.csv").open() as f:
        for r in csv.DictReader(f):
            key = (r["sequencer"], int(r["case"]))
            val = int(r["optimum"])
            if opts.setdefault(key, val) != val:
                raise ValueError(f"Inconsistent optimal values for {key}")
    jobs = [(o, s, opts[o, s]) for o in ORDERS for s in range(2000000, 2000200)]
    with Pool(5) as pool:
        results = pool.map(solve_case, jobs, chunksize=4)
    with (OUT / "other_orders.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0]))
        w.writeheader()
        w.writerows(results)
    for o in ORDERS:
        assert report[o]["proven_optimal"] == 1.0
        assert np.mean([r["optimum"] for r in results if r["sequencer"] == o]) == report[o]["optimum"]
        print(o, np.mean([r["w4"] for r in results if r["sequencer"] == o]))
    print(
        "Combined W=4 mean and gap:",
        np.mean([r["w4"] for r in results]),
        np.mean([r["w4"] - r["optimum"] for r in results]),
    )


if __name__ == "__main__":
    main()
