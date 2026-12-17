import numpy as np
import matplotlib.pyplot as plt

def simulate(liquidations_on, seed=0, sale_size=0.1, *, minute_returns=None): #function to toggle liquidations, and setting a seed ensures that the traders are the same for both liquidations on and off
    #parameters
    lam = 1.0
    mu = 1.0
    dt = 0.01
    t = 30
    n_traders = 1000
    total_position = 0.2 #combined size of all leveraged positions
    maintenance = 0.005 #minimum equity a trader must keep

    #create the traders
    rng = np.random.default_rng(seed)
    leverage = rng.uniform(2,20, n_traders)
    # Sorted from first to last to liquidate. Each threshold is crossed once.
    levels = np.sort(np.log((1 - 1/leverage) / (1 - maintenance)))[::-1]
    n_liquidated = 0
    steps_per_minute = round(1/dt)
    if minute_returns is not None:
        minute_returns = np.asarray(minute_returns, dtype=float)
        if minute_returns.shape != (t,) or not np.isfinite(minute_returns).all():
            raise ValueError("Expected 30 finite one-minute log returns")

    #starting state
    log_price = 0.0
    backlog = sale_size
    log_price_history = [log_price]

    fill_fraction = 1-np.exp(-mu*dt)
    #loop
    for i in range(int(t/dt)):
        sold = backlog * fill_fraction
        backlog = backlog - sold
        log_price = log_price - lam*sold

        # Apply observed market moves only at minute closes.
        if minute_returns is not None and (i+1) % steps_per_minute == 0:
            log_price += minute_returns[i // steps_per_minute]

        if liquidations_on:
            while n_liquidated < n_traders and log_price <= levels[n_liquidated]:
                backlog += total_position / n_traders
                n_liquidated += 1

        log_price_history.append(log_price)

    return log_price_history, n_liquidated

if __name__ == "__main__":
    #plot it
    off_history, off_n = simulate(False)
    on_history, on_n = simulate(True)

    dt = 0.01
    times = np.arange(len(off_history)) * dt
    plt.plot(times, np.exp(off_history), label="liquidations off")
    plt.plot(times,np.exp(on_history), label="liquidations on")

    plt.xlabel("time")
    plt.ylabel("price")
    plt.title("Price after one large sale, with and without liquidations")
    plt.legend()
    plt.show()

    #vary sale sizes to find out how big the shock needs to be before liquidations matter
    #sizes = [0.01,0.02,0.04,0.05,0.07,0.1,0.15,0.2]
    sizes = np.linspace(0.01, 0.2, 20)
    off_fall =[]
    on_fall = []

    for i in sizes:
        off_history, off_n = simulate(False, sale_size=i)
        on_history, on_n = simulate(True,sale_size=i)
        off_fall.append(1-np.exp(off_history[-1]))
        on_fall.append(1-np.exp(on_history[-1]))

    plt.plot(sizes, off_fall, marker="o", label="liquidations off")
    plt.plot(sizes, on_fall, marker="o", label="liquidations on")
    plt.xlabel("sale size")
    plt.ylabel("final price fall (fraction)")
    plt.title("Price fall vs sale size")
    plt.legend()
    plt.show()