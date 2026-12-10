import numpy as np
import matplotlib.pyplot as plt

from model import inital_state, total_energy, l1, l2
from analysis import simulate, angular_separation, divergence_time, poincare_points
from integrators import euler_cromer_step
from matplotlib.animation import FuncAnimation

def maximum_relative_energy_error(states):

    energy = np.array([
        total_energy(state)
        for state in states
    ])

    relative_change = (
        energy - energy[0]
    ) / abs(energy[0])

    return np.max(np.abs(relative_change))


def timestep_study(state0):

    dt_values = [0.0025, 0.005, 0.01, 0.02, 0.04]
    t_max = 30.0

    rk4_errors = []
    euler_cromer_errors = []

    print()
    print('Timestep study')
    print('dt | RK4 maximum relative error | Euler-Cromer maximum relative error')
    print('-' * 72)

    for dt in dt_values:

        # RK4 is the default method
        _, states_rk4 = simulate(state0, dt, t_max)

        _, states_ec = simulate(
            state0,
            dt,
            t_max,
            step_function=euler_cromer_step
        )

        rk4_error = maximum_relative_energy_error(states_rk4)
        ec_error = maximum_relative_energy_error(states_ec)

        rk4_errors.append(rk4_error)
        euler_cromer_errors.append(ec_error)

        print(
            f'{dt:6.4f} | '
            f'{rk4_error:26.3e} | '
            f'{ec_error:35.3e}'
        )


    # Compare the maximum errors on logarithmic axes
    plt.figure(figsize=(8, 5))

    plt.loglog(dt_values, rk4_errors, 'o-', label='RK4')
    plt.loglog(
        dt_values,
        euler_cromer_errors,
        'o-',
        label='Euler-Cromer'
    )

    plt.xlabel('Timestep dt')
    plt.ylabel('Maximum relative energy error')
    plt.title('Timestep Study: Energy Conservation')
    plt.grid()
    plt.legend()

    plt.tight_layout()
    plt.show()



def sensitivity_study(state0):

    dt = 0.005
    t_max = 50.0

    # Copy the original state and change theta1 by 0.01 degrees
    perturbed_state0 = state0.copy()
    perturbed_state0[0] += np.deg2rad(0.01)

    # Simulate both nearly identical initial conditions with RK4
    times, states_reference = simulate(state0, dt, t_max)
    _, states_perturbed = simulate(perturbed_state0, dt, t_max)

    separation = angular_separation(
        states_reference,
        states_perturbed
    )

    # when does the system divergence 
    threshold = 0.1

    t_divergence = divergence_time(
        times,
        separation,
        threshold
    )
    
    print()
    if t_divergence is None:
        print(
            f'The separation did not reach {threshold} rad '
            f'before t = {t_max}.'
        )
    else:
        print(
            f'Divergence time for separation {threshold} rad: '
            f'{t_divergence:.3f}'
    )

        
    # Compare theta1 for both runs
    plt.figure(figsize=(9, 5))

    plt.plot(
        times,
        np.rad2deg(states_reference[:, 0]),
        label='Reference run'
    )

    plt.plot(
        times,
        np.rad2deg(states_perturbed[:, 0]),
        label=r'$\theta_1 + 0.01^\circ$'
    )

    plt.xlabel('Time')
    plt.ylabel(r'$\theta_1$ (degrees)')
    plt.title('Sensitivity to Initial Conditions')
    plt.grid()
    plt.legend()

    plt.tight_layout()
    plt.show()

    # Show the separation on a logarithmic scale
    plt.figure(figsize=(9, 5))

    plt.semilogy(times, separation)

    plt.xlabel('Time')
    plt.ylabel('Angular separation (radians)')
    plt.title('Divergence of Nearly Identical Trajectories')
    plt.grid()

    plt.tight_layout()
    plt.show()


def perturbation_study(state0):
    dt = 0.005
    t_max = 50.0 
    threshold = 0.1

    perturbations_deg = [0.1, 0.01, 0.001]

    #The unperturbed reference trajectory is teh same for all comparisons
    times, states_reference = simulate(state0, dt, t_max)

    print()
    print('Initial-condition perturbation study')
    print('Initial change in theta1 | divergence time')
    print('-' * 48)

    #plot
    plt.figure(figsize=(9, 5))

    for change_deg in perturbations_deg:

            perturbed_state0 = state0.copy()
            perturbed_state0[0] += np.deg2rad(change_deg)

            _, states_perturbed = simulate(perturbed_state0, 
                                           dt, 
                                           t_max)

            separation = angular_separation(states_reference,
                                            states_perturbed)

            t_divergence = divergence_time(times, 
                                           separation,
                                           threshold)

            if t_divergence is None:
                print (f'{change_deg: 22.3f} deg | not reached')
            else:
                print(f'{change_deg:22.3f} deg | {t_divergence:.3f}')

            plt.semilogy(
                times,
                separation,
                label=rf'$\Delta \theta_1 = {change_deg}^\circ$'
            )

    plt.xlabel('Time')
    plt.ylabel('Angular separation (radians)')
    plt.title('Effect of the Initial Perturbation')
    plt.grid()
    plt.legend()
    plt.tight_layout()
    plt.show()

def divergence_timestep_study(state0):

    dt_values = [0.01, 0.005, 0.0025]
    t_max = 50.0

    perturbation_deg = 0.01
    threshold = 0.1

    perturbed_state0 = state0.copy()
    perturbed_state0[0] += np.deg2rad(perturbation_deg)

    print()
    print('Divergence timestep study')
    print('dt | divergence time')
    print('-' * 30)

    plt.figure(figsize=(9, 5))

    for dt in dt_values:

        times, states_reference = simulate(state0, dt, t_max)

        _, states_perturbed = simulate(
            perturbed_state0,
            dt,
            t_max
        )

        separation = angular_separation(
            states_reference,
            states_perturbed
        )

        t_divergence = divergence_time(
            times,
            separation,
            threshold
        )

        if t_divergence is None:
            print(f'{dt:6.4f} | not reached')
        else:
            print(f'{dt:6.4f} | {t_divergence:.3f}')

        plt.semilogy(
            times,
            separation,
            label=f'dt = {dt}'
        )

    plt.axhline(
        threshold,
        color='black',
        linestyle='--',
        label='Divergence threshold'
    )

    plt.xlabel('Time')
    plt.ylabel('Angular separation (radians)')
    plt.title('Timestep Dependence of Trajectory Divergence')
    plt.grid()
    plt.legend()
    plt.tight_layout()
    plt.show()


#
def poincare_study(state0):

    dt = 0.005
    t_max = 500.0

    # Long RK4 simulation to collect many section crossings
    _, states = simulate(state0, dt, t_max)

    theta1_section, omega1_section = poincare_points(states)

    print()
    print('Number of Poincare-section points:', len(theta1_section))

    plt.figure(figsize=(7, 5))

    plt.scatter(
        theta1_section,
        omega1_section,
        s=12
    )

    plt.xlabel(r'$\theta_1$ (radians)')
    plt.ylabel(r'$\omega_1$')
    plt.title(r'Poincaré Section: $\theta_2 = 0$, $\omega_2 > 0$')
    plt.grid()

    plt.tight_layout()
    plt.show()


def compare_poincare_sections(regular_state0, chaotic_state0):

    dt = 0.005
    t_max = 500.0

    cases = [
        ('Regular motion', regular_state0),
        ('Chaotic motion', chaotic_state0)
    ]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    for ax, (name, state0) in zip(axes, cases):

        _, states = simulate(state0, dt, t_max)

        theta1_section, omega1_section = poincare_points(
            states
        )

        ax.scatter(
            theta1_section,
            omega1_section,
            s=12
        )

        ax.set_xlabel(r'$\theta_1$ (radians)')
        ax.set_ylabel(r'$\omega_1$')
        ax.set_title(name)
        ax.grid()

    fig.suptitle(
        r'Poincaré Sections: $\theta_2 = 0$, $\omega_2 > 0$'
    )

    plt.tight_layout()
    plt.show()


def integrator_agreement_study(state0):

    dt = 0.005
    t_max = 30.0

    # Same initial condition with both integrators
    times, states_rk4 = simulate(state0, dt, t_max)

    _, states_ec = simulate(
        state0,
        dt,
        t_max,
        step_function=euler_cromer_step
    )

    separation = angular_separation(states_rk4, states_ec)

    plt.figure(figsize=(9, 5))

    # Compare the first angular position at short times
    plt.plot(
        times,
        np.rad2deg(states_rk4[:, 0]),
        label='RK4'
    )

    plt.plot(
        times,
        np.rad2deg(states_ec[:, 0]),
        label='Euler-Cromer'
    )

    plt.xlim(0, 10)
    plt.xlabel('Time')
    plt.ylabel(r'$\theta_1$ (degrees)')
    plt.title('Short-Time Integrator Agreement')
    plt.grid()
    plt.legend()

    plt.tight_layout()
    plt.show()

    plt.figure(figsize=(9, 5))

    plt.semilogy(
        times,
        np.maximum(separation, 1e-12)
    )

    plt.xlabel('Time')
    plt.ylabel('Angular separation (radians)')
    plt.title('RK4 versus Euler-Cromer Trajectory Separation')
    plt.grid()

    plt.tight_layout()
    plt.show()

#animation of the pendel
def animate_double_pendulum(times, states):

    theta1 = states[:, 0]
    theta2 = states[:, 2]

    # Cartesian positions of both masses
    x1 = l1 * np.sin(theta1)
    y1 = -l1 * np.cos(theta1)

    x2 = x1 + l2 * np.sin(theta2)
    y2 = y1 - l2 * np.cos(theta2)

    fig, ax = plt.subplots(figsize=(6, 6))

    limit = l1 + l2 + 0.2

    ax.set_xlim(-limit, limit)
    ax.set_ylim(-limit, limit)
    ax.set_aspect('equal')
    ax.grid()
    ax.set_xlabel('x')
    ax.set_ylabel('y')
    ax.set_title('Double Pendulum Animation')

    # Rods and masses
    pendulum, = ax.plot(
        [],
        [],
        'o-',
        linewidth=2,
        markersize=10
    )

    time_label = ax.text(
        0.02,
        0.95,
        '',
        transform=ax.transAxes
    )

    # Show about 600 frames, independent of the simulation length
    frame_skip = max(1, len(times) // 600)

    def initialize():

        pendulum.set_data([], [])
        time_label.set_text('')

        return pendulum, time_label

    def update(frame):

        pendulum.set_data(
            [0, x1[frame], x2[frame]],
            [0, y1[frame], y2[frame]]
        )

        time_label.set_text(f't = {times[frame]:.2f}')

        return pendulum, time_label

    animation = FuncAnimation(
        fig,
        update,
        frames=range(0, len(times), frame_skip),
        init_func=initialize,
        interval=20,
        blit=True
    )

    plt.show()

    return animation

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

    #animation
    animation = animate_double_pendulum(times, states)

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

    #timestep study
    timestep_study(state0)

    #different dt too show the chaos
    sensitivity_study(state0)

    #changing the initial conditions a littel bit to see how much it influence the divergence
    perturbation_study(state0)

    #proving the the divergence is not just because of dt it is a real physical effect
    divergence_timestep_study(state0)

    #poiincare 
    #poincare_study(state0)

    #comparison of poincare diagramms 
    regular_state0 = inital_state(
                        theta1_deg=10.0,
                        omega1=0.0,
                        theta2_deg=5.0,
                        omega2=0.0
                        )

    compare_poincare_sections(
    regular_state0,
    state0)

    #comarison ec with RK4
    integrator_agreement_study(state0)
if __name__ == '__main__':
    main()
    