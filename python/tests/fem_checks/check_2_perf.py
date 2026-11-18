import sys, time
t00 = time.perf_counter()
sys.argv = ["x", sys.argv[1], sys.argv[2], sys.argv[3], "1e-6"]
exec(open(__file__.replace("check_2_perf.py", "check_2_test.py")).read().split("results = {}")[0])
solver = sys.argv[3]
t0 = time.perf_counter(); pmesh, model, system = build(); comm.Barrier(); tb = time.perf_counter() - t0
if comm.rank == 0: print(f"{solver}: build {tb:.2f}s, {system.global_true_size} dofs, {comm.size} ranks", flush=True)
for k, t in enumerate([1e-3, 2e-3, 3e-3, 5e-3, 7e-3]):
    model.element_loads["Js"][model.attributes == 2, 2] = J0
    t0 = time.perf_counter()
    r = system.step(t, transient_effects=True, solver=solver, tolerance=1e-10)
    comm.Barrier(); ts = time.perf_counter() - t0
    if comm.rank == 0: print(f"  t={t:.0e} {ts:6.2f}s reused={r['reused']!s:5s} it={r.get('iterations','-')} true={r['true_residual']:.1e}", flush=True)
