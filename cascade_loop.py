import numpy as np
import matplotlib.pyplot as plt

def simulate(liquidations_on, seed=0): #function to toggle liquidations, and setting a seed ensures that the traders are the same for both liquidations on and off
    #parameters
    sale_size = 0.1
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
    liq_level = []
    position = []
    alive = []
    for i in range(n_traders):
        liq_level.append(np.log((1-1/leverage[i]) / (1 - maintenance)))
        position.append(total_position/n_traders)
        alive.append(True)

    #starting state
    log_price = 0.0
    backlog = sale_size
    log_price_history = [log_price]

    #loop
    for i in range(int(t/dt)):
        sold = backlog * (1-np.exp(-mu*dt))
        backlog = backlog - sold
        log_price = log_price - lam*sold

        if liquidations_on:
            for j in range(n_traders):
                if alive[j] and log_price <= liq_level[j]:
                    backlog = backlog + position[j]
                    alive[j] = False

        log_price_history.append(log_price)

    n_liquidated = n_traders - sum(alive) #number of traders liquidated
    return log_price_history, n_liquidated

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