import numpy as np

from model import derivatives
from integrators import rk4_step

def simulate(state0, dt, t_max, step_function=rk4_step):

# Check that the timestep is positive
    if dt <= 0:
        raise ValueError('dt must be positive')

 # Check that the simulation time is positive
    if t_max <= 0:
            raise ValueError('t_max must be positive')

    n_steps = int(round(t_max / dt))

    # Ensure that the requested final time matches the timestep
    if not np.isclose(n_steps * dt, t_max):
        raise ValueError('t_max must be divisible by dt.')

    # erstellt einen zeitarray 
    times = np.arange(n_steps +1) * dt

#erstellt eine Tabelle in der dann Zeitpunkte und die 4 Zustandsvektoren gespeichert werden 

    states = np.zeros((n_steps +1, 4))

#erste zelle aus sates ist unser anfangszustand
    states[0] = state0

    for step in range(n_steps):

         states[step + 1] = step_function (derivatives,
                                           states[step],
                                           dt)

    return times, states 


#chaos 
def angular_separation(states_a, states_b):

    # Smallest angular differences within [-pi, pi]
    delta_theta1 = np.arctan2(
        np.sin(states_a[:, 0] - states_b[:, 0]),
        np.cos(states_a[:, 0] - states_b[:, 0])
    )

    delta_theta2 = np.arctan2(
        np.sin(states_a[:, 2] - states_b[:, 2]),
        np.cos(states_a[:, 2] - states_b[:, 2])
    )

    # Combined separation of both angular positions
    return np.hypot(delta_theta1, delta_theta2)

def divergence_time(times, separation , threshold=0.1):

    #find all times where the separation reaches the threshold
    indices = np.where(separation >= threshold)[0]

    #checks if the trajecotries did not separate enough during the simulation
    if len(indices) == 0:
          return None
 
    return times[indices[0]]


#Poincare section

def poincare_points(states):

    theta1 = states[:, 0]
    theta2 = states[:, 2]
    omega1 = states[:, 1]
    omega2 = states[:, 3]

    # Map theta2 into the interval [0, 2*pi)
    theta2_phase = np.mod(theta2, 2 * np.pi)

    # Detect crossings of theta2 = 0 with positive angular velocity
    crossings = (
        (theta2_phase[:-1] > theta2_phase[1:])
        & (omega2[1:] > 0)
    )

    indices = np.where(crossings)[0] + 1

    # Wrap theta1 into [-pi, pi] for the plot
    theta1_section = np.arctan2(
        np.sin(theta1[indices]),
        np.cos(theta1[indices])
    )

    omega1_section = omega1[indices]

    return theta1_section, omega1_section