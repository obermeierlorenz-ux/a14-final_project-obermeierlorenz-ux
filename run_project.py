import numpy as np
import matplotlib.pyplot as plt

from model import inital_state
from analysis import simulate

def main():

    #try
    state0 = inital_state(theta1_deg = 120,
                          omega1 = 1,
                          theta2_deg = -10, 
                          omega2 = 0.0)

    dt = 0.01
    t_max = 30

    #Run rk4
    times, states = simulate(state0, dt, t_max)


    # rad back to degree
    theta1 = np.rad2deg(states[:,0])
    theta2 = np.rad2deg(states[:,2])

    print('inital state:',states[0])
    print('final state:',states[-1])

    #plot of both angular postions over time

    plt.figure(figsize=(9, 5))

    plt.plot(times, theta1, label=r'$\theta_1$')
    plt.plot(times, theta2, label=r'$\theta_2$')

    plt.xlabel('Time')
    plt.ylabel('Angle (degrees)')
    plt.title('Double Pendulum: RK4 Angular Positions')
    plt.grid()
    plt.legend()

    plt.tight_layout()
    plt.show()

if __name__ == '__main__':
    main()