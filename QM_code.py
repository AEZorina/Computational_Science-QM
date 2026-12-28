import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell
def _():
    import numpy as np
    import matplotlib.pyplot as plt
    import scipy

    print("helloworld")
    print('doei world')
    return np, plt, scipy


@app.cell
def _():
    import marimo as mo

    return (mo,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ##Part 1
    """)


@app.cell
def _(np, plt):
    #defining constants
    D = 2 #m
    lmbd = 50e-12 #m
    a = 100e-9 #m
    d = 400e-9 #m

    #defining a range to plot X
    X1 = np.linspace(-lmbd*D/a,lmbd*D/a,1000)

    #defining a function for P1
    def P1(X):
        return a/(lmbd*D)* ((np.sin(np.pi*a*X/(lmbd*D))*D*lmbd/(np.pi*a*X)))**2

    P1_values = P1(X1)

    _fig,_ax = plt.subplots()
    _ax.plot(X1,P1_values)
    _ax.set_xlabel("$X$ (m)")
    _ax.set_ylabel(r"$P_1(X)$ (m$^{-1}$)")
    _ax.ticklabel_format(axis='x', style='sci', scilimits=(0, 0))
    plt.show()
    return D, P1, a, lmbd


@app.cell
def _(a, np):
    dx = 1e-9 #m
    Lx = 32e-6 #m
    N = int(Lx/dx)

    #making aperture function which is one 
    x = (np.arange(N)-N/2)*dx

    #building psi_0 for a single slit
    psi_0 = 1/np.sqrt(a) * (x<a/2) * (x>-a/2) #intervals smaller or equal
    # the integral of |A|^2 is a

    #verifying that psi_0 is normalised
    sum = np.sum(np.abs(psi_0)**2*dx)

    print(f"The sum is {sum}, thus the psi_0 is normalised.")
    print(f"The normalisation integral is {sum}.")
    return Lx, N, dx, psi_0, x


@app.cell
def _(D, Lx, N, P1, dx, lmbd, np, plt, psi_0, scipy):
    #taking fourier transform of psi_0
    F = np.fft.fft(psi_0)
    f = np.fft.fftfreq(N,dx)

    X = lmbd*D*f

    #calculating and normalising the density on the screen P
    #defining function for P
    def P(x,dx):
        return ((dx)**2/(lmbd*D)) * np.abs(F)**2

    P = P(X,dx)

    X_shift = np.fft.fftshift(X)
    P_shift = np.fft.fftshift(P)

    #screen spacing
    dX = lmbd*D/Lx

    #verifying normalisation with integral P(X)dX:
    normalisation_P = np.sum(P_shift) * dX
    print(f"The normalisation of P(X) is {normalisation_P}. (sum-method)")
    normalisation2_P = scipy.integrate.simpson(P_shift,X_shift)
    print(f'The normalisation of P(X) is {normalisation2_P}. (Simpson-method)')

    #plotting P(X) with the Fourier transform and P1(X)
    #X is given in millimetres (multiplied with 1e3) and P in 1/mm (multiplied with 1e-3)
    _fig, _ax = plt.subplots()
    _ax.plot(X_shift*1e3, P_shift*1e-3, label='FFT P(X)')
    _ax.plot(X_shift*1e3, P1(X_shift)*1e-3, '--', label=r'Theoretical P$_1$(X)')
    _ax.set_xlabel(r'$X$ (mm)')
    _ax.set_ylabel(r'$P(X)$ (mm$^{-1}$)')
    _ax.legend()
    #_ax.ticklabel_format(axis='x', style='sci', scilimits=(0, 0))
    #_ax.set_xlim(-4,4)
    plt.show()


@app.cell
def _(D, dx, lmbd, np, x):
    #determining the width of the central peak for three different split widths:
    a_values = np.array([50,100,200])*1e-9 #m (split widths)

    #calculating the theoretical widths of the central peak at each given split width
    theory_widths = 2*lmbd*D/a_values

    #determining the measured widths of the central peak at each givens plit width
    measured_widths = []

    #defining a function for the amplitude and the derivative to find roots using Newton's method
    def amplitude(X,psi):
        return np.real(dx*np.sum(psi*np.exp(-2j*np.pi*x*X/(lmbd*D))))

    def derivative(X,psi):
        return np.real(dx*np.sum(psi*(-2j*np.pi*x/(lmbd*D))*np.exp(-2j*np.pi*x*X/(lmbd*D))))

    #defining a function for Newton's method
    def Newton(X0, func, derivative, psi, epsilon):
        error=1
        while error>epsilon:
            X_new = X0 - func(X0,psi)/derivative(X0,psi)
            error = abs(X_new-X0)
            X0 = X_new
        return X0,error

    #we use the method on the amplitude, not the probability density P(X) because the amplitudes sign changes at a root!
    for _i in a_values:
        #defining the wavefunction psi_0
        psi_0_2 = 1/np.sqrt(_i) * (x<_i/2) * (x>-_i/2)
        #psi_0 = 1/np.sqrt(i)*((x>=-i/2) & (x<i/2))??

        #theoretical zeros around the central peak
        X0 = lmbd*D/_i

        #finding the first zeros (left and right of the central peak) using Newton's method
        #starting value close to theoretical value as initial guess
        X0_left, error_left = Newton(-0.75*X0, amplitude, derivative, psi_0_2, 1e-12)
        X0_right, error_right = Newton(0.75*X0, amplitude, derivative, psi_0_2, 1e-12)

        #calculating the measured width
        measured_width = X0_right - X0_left
        measured_widths.append(measured_width)

    measured_widths = np.array(measured_widths)

    #tabulating the slit width and measured center peak width next to the theoretical center peak width (2*lambda*D/a) for every given value of a
    #since the calculations were done in meters, the values in the table are multiplied with 1e3 to obtain values in mm.
    print('Slit width (nm) | Measured width (mm) | Theoretical width (mm)')
    for i in range(len(a_values)):
        print(f'{a_values[i]*1e9:.0f} | {measured_widths[i]*1e3:.3f} | {theory_widths[i]*1e3:.3f}')


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    A narrowerd slit gives a wider pattern on the screen since the width of the central peak is inversely proportional to the width of the slit by $\Delta$X = $\frac{2\lambda D}{a}$. Thus, if the width of the slit a decreases, the width of the central peak increases. A narrower slit causes greater diffraction of the wave.

    The measured widths are in line with the theoretical values. Minor differences can occur due to the accuracy of the chosen root-finding method (Newton's method in this case) or because of the finite resolution of the numerical grid (or roundinng-errors).
    """)


@app.cell
def _():
    a2 = 100*1e-9 #m (slit width)


if __name__ == "__main__":
    app.run()
