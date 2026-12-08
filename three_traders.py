import numpy as np

#liquidation chain test with 3 traders

#parameters
sale_size = 0.1
lam = 1.0 #price impact
mu = 1.0 #selling rate
dt = 1.0 #time step, deliberately big
t = 5 #no of steps

#traders
#3 parallel lists, each index represents one trader
#values are made up for the test, in larger model it would be random values
liq_level = [-0.05, -0.11, -0.30] #log price at which trader i gets liquidated
position = [0.02, 0.02, 0.02] #how much trader i sells upon liquidation
alive = [True, True, True] #whether trader i is still holding

#starting state
log_price = 0.0 #price starts at 1 (ln(1) = 0)
backlog = sale_size

#loop
for i in range(1, t+1):
    sold = backlog * (1 - np.exp(-mu * dt))
    backlog = backlog - sold
    log_price = log_price - lam * sold

    after_sale = backlog #save a copy of backlog
    liquidated = [] #creates empty list to hold what was caught in this specific step
    #liquidation check
    for j in range(len(liq_level)):
        if alive[j] and log_price <= liq_level[j]:
            backlog = backlog + position[j] #add liquidated position to backlog to be sold
            alive[j] = False
            liquidated.append("ABC"[j]) #adds liquidated trader to empty list


    print(i, round(sold,4), round(after_sale,4), round(log_price,4), liquidated, round(backlog,4))

