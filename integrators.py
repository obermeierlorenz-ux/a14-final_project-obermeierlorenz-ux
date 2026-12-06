import numpy as np

def rk4_step(derivatives, state, dt):

    #slope of the beginning of the timestep
    k1 = derivatives (state)

    #slope at the midpoint with k1
    k2 = derivatives(state + 0.5 * dt * k1)

    #slope at the midpoint with k2
    k3 = derivatives(state + 0.5 * dt * k2)

    #slope at the end of the timestep with k3
    k4 = derivatives(state + dt * k3)

    #weighted average of the four slopes
    return state + (dt/6.0) * (k1
                               +2.0 * k2
                               +2.0 * k3
                               +k4)


def euler_cromer_step(derivatives, state, dt):

    theta1, omega1, theta2, omega2 = state

    #current angular accelerations
    rates = derivatives(state)
    alpha1 = rates[1]
    alpha2 = rates[3]

    #update angular velocities first 
    omega1_new = omega1 + alpha1 * dt
    omega2_new = omega2 + alpha2 * dt

    #updating the angles with the new velocities
    theta1_new = theta1 + omega1_new * dt
    theta2_new = theta2 + omega2_new * dt

    return np.array([theta1_new, omega1_new,
                    theta2_new,omega2_new])