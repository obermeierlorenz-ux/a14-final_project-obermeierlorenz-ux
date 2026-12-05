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


