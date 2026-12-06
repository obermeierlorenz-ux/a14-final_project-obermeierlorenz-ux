import numpy as np

m1 = 1.0
m2 = 2.0

l1 = 1.0
l2 = 1.0

g = 1.0

#changing grad in rad 
def inital_state(theta1_deg, omega1, theta2_deg, omega2):

    theta1 = np.deg2rad(theta1_deg)
    theta2 = np.deg2rad(theta2_deg)

    return np.array([theta1, omega1, theta2, omega2], dtype=float)


#angular acceleration
def derivatives(state):

    theta1, omega1, theta2, omega2 = state

#relative angle between the two pendulums
    delta = theta1 - theta2

    denominator = (
        2 * m1 + m2
        - m2 * np.cos(2 * delta)
    )

#formulas derived form mechanics 
    alpha1 = (
        -g * (2 * m1 + m2) * np.sin(theta1)
        -m2 * g * np.sin(theta1 - 2 * theta2)
        -2 * np.sin(delta) * m2 * (
            omega2**2 * l2
            + omega1**2 * l1 * np.cos(delta)
        )
    ) / (l1 * denominator)
#formulas derived form mechanics 
    alpha2 = (
        2 * np.sin(delta) * (
            omega1**2 * l1 * (m1 + m2)
            + g * (m1 + m2) * np.cos(theta1)
            + omega2**2 * l2 * m2 * np.cos(delta)
        )
    ) / (l2 * denominator)

#retun the time derivatives of the state vector
    return np.array(
        [omega1, alpha1, omega2, alpha2],
        dtype=float
    )

def total_energy(state):

    theta1, omega1, theta2, omega2 = state

    #relative angle between the pendulums
    delta = theta1 - theta2

    kinetic = (0.5 * (m1 + m2) * l1**2 * omega1**2
               + 0.5 * m2 * l2**2 * omega2**2
               + m2 * l1 * l2 ** omega1 * omega2 * np.cos(delta))

    potential = (-(m1+m2) * g * l1 * np.cos(theta1)
                 -m2 * g * l2 * np.cos(theta2))

    return kinetic + potential


