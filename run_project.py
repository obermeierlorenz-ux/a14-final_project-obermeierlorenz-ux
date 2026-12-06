import numpy as np
import matplotlib.pyplot as plt

from model import inital_state, total_energy
from analysis import simulate
from integrators import euler_cromer_step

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

    #run euler-cormer
    times_ec ,states_ec = simulate(state0, 
                                   dt,
                                   t_max,
                                   step_function = euler_cromer_step
                                   )
    #calculate the total energy at every stored timestep for rk4
    energy = np.array([total_energy(state)
                       for state in states])

    #energy change relative to the initeal energy
    relative_energy_change = (energy - energy[0]) / abs(energy[0])

    #energy for ec
    energy_ec = np.array([total_energy(state)
                         for state in states_ec])

    relative_energy_change_ec = (energy_ec - energy_ec[0]) / abs(energy_ec[0])#

    # test for the energy calculations
    print('Initial energy:', energy[0])
    print('RK4 largest absolute energy change:',
        np.max(np.abs(energy - energy[0])))

    print('Euler-Cromer initial energy:', energy_ec[0])
    print('Euler-Cromer largest absolute energy change:',
        np.max(np.abs(energy_ec - energy_ec[0])))

    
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


    # Plot the relative energy change
    # Compare energy conservation of both integrators
    plt.figure(figsize=(9, 5))

    plt.plot(
        times,
        relative_energy_change,
        label='RK4'
    )

    plt.plot(
        times_ec,
        relative_energy_change_ec,
        label='Euler-Cromer'
    )

    plt.xlabel('Time')
    plt.ylabel('Relative energy change')
    plt.title('Energy Conservation: RK4 vs Euler-Cromer')
    plt.grid()
    plt.legend()

    plt.tight_layout()
    plt.show()


    #plot for absolut energy changes
    plt.figure(figsize=(9, 5))

    plt.plot(
        times,
        energy - energy[0],
        label='RK4'
    )

    plt.plot(
        times_ec,
        energy_ec - energy_ec[0],
        label='Euler-Cromer'
    )

    plt.xlabel('Time')
    plt.ylabel('Energy change')
    plt.title('Energy Change: RK4 vs Euler-Cromer')
    plt.grid()
    plt.legend()

    plt.tight_layout()
    plt.show()

if __name__ == '__main__':
    main()