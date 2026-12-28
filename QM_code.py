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


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### QM5.1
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
    def amplitude(X,psi,x):
        return np.real(dx*np.sum(psi*np.exp(-2j*np.pi*x*X/(lmbd*D))))

    def derivative(X,psi,x):
        return np.real(dx*np.sum(psi*(-2j*np.pi*x/(lmbd*D))*np.exp(-2j*np.pi*x*X/(lmbd*D))))

    #defining a function for Newton's method
    def Newton(X0, func, derivative, psi,x , epsilon):
        error=1
        while error>epsilon:
            X_new = X0 - func(X0,psi,x)/derivative(X0,psi,x)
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
        X0_left, error_left = Newton(-0.75*X0, amplitude, derivative, psi_0_2,x , 1e-12)
        X0_right, error_right = Newton(0.75*X0, amplitude, derivative, psi_0_2,x , 1e-12)

        #calculating the measured width
        measured_width = X0_right - X0_left
        measured_widths.append(measured_width)

    measured_widths = np.array(measured_widths)

    #tabulating the slit width and measured center peak width next to the theoretical center peak width (2*lambda*D/a) for every given value of a
    #since the calculations were done in meters, the values in the table are multiplied with 1e3 to obtain values in mm.
    print('Slit width (nm) | Measured width (mm) | Theoretical width (mm)')
    for i in range(len(a_values)):
        print(f'{a_values[i]*1e9:.0f} | {measured_widths[i]*1e3:.3f} | {theory_widths[i]*1e3:.3f}')
    return Newton, amplitude, derivative


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    A narrowerd slit gives a wider pattern on the screen since the width of the central peak is inversely proportional to the width of the slit by $\Delta$X = $\frac{2\lambda D}{a}$. Thus, if the width of the slit a decreases, the width of the central peak increases. A narrower slit causes greater diffraction of the wave.

    The measured widths are in line with the theoretical values. Minor differences can occur due to the accuracy of the chosen root-finding method (Newton's method in this case) or because of the finite resolution of the numerical grid (or roundinng-errors).
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### QM5.2
    """)


@app.cell
def _(D, Lx, lmbd, np):
    a2 = 100*1e-9 #m (slit width)
    dx_values = np.array([5,2,1,0.5])*1e-9 #m (grid spacings)
    # Lx is defined earlier with the correct value of 32e-6 m.

    #computing P(X) for the given values of dx af fixed Lx=32 micro m:
    max_differences = []

    for j in dx_values:
        N2 = int(Lx/j)
        x2 = (np.arange(N2)-N2/2)*j

        #building psi_0 for a single slit
        psi_02 = 1/np.sqrt(a2) * (x2<a2/2) * (x2>-a2/2)

        #taking fourier transform of psi_0
        F2 = np.fft.fft(psi_02)
        f2 = np.fft.fftfreq(N2,j)

        X2 = lmbd*D*f2

        #calculating and normalising the density on the screen P
        P2 = j**2/(lmbd*D) * np.abs(F2)**2

        X_shift2 = np.fft.fftshift(X2)
        P_shift2 = np.fft.fftshift(P2)

        #theoretical probability density
        ##P1_theory = a2/(lmbd*D)* ((np.sin(np.pi*a2*X_shift2/(lmbd*D))*D*lmbd/(np.pi*a2*X_shift2)))**2
        #using np.sinc to solve problem at X=0 deviding by 0:
        P1_theory = a2/(lmbd*D) * np.sinc(a2*X_shift2/(lmbd*D))**2

        #only considering |X|<5 mm
        mask = np.abs(X_shift2) < 5e-3

        #maximum differences
        max_difference = np.max(np.abs(P_shift2[mask]-P1_theory[mask]))
        max_differences.append(max_difference)

    #tabulating the largest difference between P and P1 for |X| < 5mm
    print('dx (nm) | max difference')
    for i_ in range(len(dx_values)):
        print(f'{dx_values[i_]*1e9} | {max_differences[i_]:.4f}')
    return (a2,)


@app.cell
def _(D, Newton, a2, amplitude, derivative, dx, lmbd, np):
    Lx_values = np.array([4,8,32,128])*1e-6 #m
    #dx is defined earlier with the correct value of 1e-9 m.
    #a is defined earlier with the correct value of 100e-9 m. (as a2)

    screen_spacings = []
    measured_widths2 = []

    for _Lx in Lx_values:
        N3 = int(_Lx/dx)
        x3 = (np.arange(N3)-N3/2)*dx
    
        #building psi_0 for a single slit
        psi_03 = 1/np.sqrt(a2) * (x3<a2/2) * (x3>-a2/2)

        #taking fourier transform of psi_0
        F3 = np.fft.fft(psi_03)
        f3 = np.fft.fftfreq(N3,dx)

        X3= lmbd*D*f3

        #calculating and normalising the density on the screen P
        P3 = dx**2/(lmbd*D) * np.abs(F3)**2

        X_shift3 = np.fft.fftshift(X3)
        P_shift3 = np.fft.fftshift(P3)    

        screen_spacings.append(lmbd*D/_Lx)
        X02 = lmbd*D/a2

        X0_left2, error_left2 = Newton(-0.75*X02, amplitude, derivative, psi_03, x3, 1e-12)
        X0_right2, error_right2 = Newton(0.75*X02, amplitude, derivative, psi_03, x3, 1e-12)
        measured_widths2.append(X0_right2-X0_left2)

    #tabulating the screen spacing and the measured width of the central peak
    print('Lx (micro m) | Screen spacing (mm) | Measured width (mm)')
    for i__ in range(len(Lx_values)):
        print(f'{Lx_values[i__]*1e6} | {screen_spacings[i__]*1e3} | {measured_widths2[i__]*1e3}')


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The first change (decreasing the screen spacing) while $L_x$ says constant:

    If $\Delta x$ decreases while $L_x$ stays constant, the slit has more gridpoints (the gridpoints are closer together). This results in a more accurate slit, because of the increase in grid points. Therefore, the diffraction pattern becomes more accurate and $P(X)$ alignes better with $P_1(X)$. Since $L_x$ is held constant, $\Delta X$ doesn't change.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The second change (adding zeros around the slit and increasing Lx) while $\delta x$ remains constant:

    An increase in $L_x$ while $\delta x$ remains constant causes the spacing between screen points to be smaller, since $\Delta X$ = $\frac{\lambda D}{L_x}$. As a result, the diffraction pattern does not change, but becomes more detailed. The precision of the central peak width measurement depends on the screen spacing $\Delta X$. The positions of the first zeros can be determined more accurately with smaller spacings.

    The theoretical width of the central peak remains constant while increasing $L_x$, since increasing $L_x$ improves the numerical resolution of the measurement, but does not change the actual width of the central peak.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Part2
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ###QM5.3
    """)


if __name__ == "__main__":
    app.run()
