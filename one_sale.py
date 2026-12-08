import numpy as np
import matplotlib.pyplot as plt

#modeling one large sale that moves the price, to act as the trigger of the crash
#the sell order is filled gradually rather than all in one go

#parameters
sale_size = 0.1 # size of the large sale
lam = 1.0 # price impact (lambda)
mu = 1.0 # selling rate
dt = 0.01 # time step
t = 30 # total time

#starting values
log_price = 0.0 # ln P, so P starts at 1
backlog = sale_size # backlog starts as the whole sale
log_price_history = [log_price] # history of log_price, one entry per step

#loop
for i in range(int(t / dt)):
    sold = backlog * (1 - np.exp(-mu * dt))
    backlog = backlog - sold
    log_price = log_price - lam * sold
    log_price_history.append(log_price)



#plot
times = np.arange(len(log_price_history)) * dt
plt.plot(times, np.exp(log_price_history))
plt.xlabel("time")
plt.ylabel("price")
plt.show()

print("final log price:", log_price)
print("log price at t=1:", log_price_history[100])
print("final backlog:", backlog)
