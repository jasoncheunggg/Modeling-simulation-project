"""Five-minute toy market. Run directly to see the original trace and random trials."""
import numpy as np

LEVELS = np.array([-.05, -.11, -.30])
POSITIONS = np.full(3, .02)


def simulate_three(levels=LEVELS, positions=POSITIONS, shocks=None, feedback=True):
    shocks = np.zeros(5) if shocks is None else shocks
    alive = np.ones(3, dtype=bool)
    price, backlog = 0., .1
    trace = []
    for step, shock in enumerate(shocks,1):
        sold = backlog * (1-np.exp(-1.))
        backlog -= sold
        price += shock - sold
        hit = alive & (price <= levels) & feedback
        alive[hit] = False
        after_sale = backlog
        backlog += positions[hit].sum()
        names = [name for name,flag in zip("ABC",hit) if flag]
        trace.append((step,sold,after_sale,price,names,backlog))
    return trace


def random_three(rng, sigma):
    levels = LEVELS*rng.uniform(.90,1.10,3)
    raw = rng.uniform(.5,1.5,3)
    positions = .06*raw/raw.sum()
    return levels, positions, rng.normal(0,sigma,5)


if __name__ == "__main__":
    from calibrated import prices
    for step,sold,after,x,names,end in simulate_three():
        print(step,round(sold,4),round(after,4),round(x,4),names,round(end,4))
    sigma = np.median(prices()[:273].std(axis=1,ddof=1))
    rng = np.random.default_rng(202512)
    counts = np.zeros(4,dtype=int)
    for _ in range(2000):
        trace = simulate_three(*random_three(rng,sigma))
        counts[sum(len(row[4]) for row in trace)] += 1
    print("Random trials by number liquidated (0, 1, 2, 3):", counts)
