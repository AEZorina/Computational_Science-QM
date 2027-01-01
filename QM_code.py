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
    return D, P1, a, d, lmbd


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
    return X_shift, dX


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
    ## Part 2
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### QM5.3
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    #### Question 1
    """)


@app.cell
def _(mo):
    mo.image(src="QM5.3 - Question 1.jpeg", width=800)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    #### Questions 2 & 3
    """)


@app.cell
def _(D, a, d, dX, dx, lmbd, np, x):
    #Linkerspleet (midden op -d/2) ---
    _A_L = ((x >= -d/2 - a/2) & (x < -d/2 + a/2))
    _psi_L = _A_L / np.sqrt(np.sum(np.abs(_A_L)**2) * dx)

    _psi_tilde_L = np.fft.fftshift(np.fft.fft(_psi_L)) * dx
    Phi_L = _psi_tilde_L / np.sqrt(lmbd * D)

    #Rechterspleet (midden op +d/2) ---
    _A_R = ((x >= +d/2 - a/2) & (x < +d/2 + a/2))
    _psi_R = _A_R / np.sqrt(np.sum(np.abs(_A_R)**2) * dx)

    _psi_tilde_R = np.fft.fftshift(np.fft.fft(_psi_R)) * dx
    Phi_R = _psi_tilde_R / np.sqrt(lmbd * D)

    #Kansdichtheden P_both, P_mix en interferentieterm tussen de spleten
    P_both = np.abs(Phi_L + Phi_R)**2 / 2
    P_mix  = (np.abs(Phi_L)**2 + np.abs(Phi_R)**2) / 2 #50/50 mengsel: 1 spleet per keer open (kansen)
    interf = P_both - P_mix

    #Normalisatie check en vergelijking met 2 spleten tegelijk op 2 manieren:
    print("Integraal P_both dX:", np.sum(P_both) * dX)
    print("Integraal P_mix dX :", np.sum(P_mix) * dX)

    #3e manier apertures beide open zetten en dan FFT nemen
    _A_dubbel = _A_L + _A_R
    _psi_dubbel = _A_dubbel / np.sqrt(np.sum(np.abs(_A_dubbel)**2) * dx)
    _Phi_dubbel = np.fft.fftshift(np.fft.fft(_psi_dubbel)) * dx / np.sqrt(lmbd * D)
    _P_dubbel = np.abs(_Phi_dubbel)**2

    print("Max verschil met directe 2-spleten FFT:", np.max(np.abs(P_both - _P_dubbel)))
    return P_both, P_mix, Phi_L, interf


@app.cell
def _(P_both, P_mix, X_shift, interf, plt):
    #Plots P_both, P_mix en de interferentieterm (tussen de 2 spleten)
    _fig, _ax = plt.subplots()


    _ax.plot(X_shift*1e3, P_both*1e-3, label='P_both(X)')
    _ax.plot(X_shift*1e3, P_mix*1e-3, '--', label='P_mix(X)')
    _ax.plot(X_shift*1e3, interf*1e-3, ':', label='Interference term')
    _ax.set_xlim(-2, 2)
    _ax.set_xlabel('$X$ (mm)')
    _ax.set_ylabel(r'$P(X)$ (mm$^{-1}$)')
    _ax.legend()
    plt.show()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    #### Question 4
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    1. How opening a second slit can reduce the detection probability at certain positions:
    - Because the left slit is located at x = -d/2 and the right slit at x = +d/2, the waves Phi_L(X) and Phi_R(X) arrive at the screen with a path-length difference, which causes a phase difference $= 2*\pi*d*X / (\lambda D)$.
    - At positions X where the two waves arrive out of phase (phase difference = pi, 3pi, ...), the interference term Re(Phi_L* Phi_R) becomes negative (destructive interference). Therefore, P_both = P_mix + Re(Phi_L* Phi_R) becomes smaller than P_mix, and drops to zero at the dark fringes.

    2. Why the 50/50 mixture (P_mix) is different:
    - In the 50/50 mixture, only one slit is open at a time, so each particle passes through one specific slit and is not in a superposition of both slits. Between the aperture and the screen, there is no second wave to interfere with. The interference term Re(Phi_L* Phi_R) is zero and we simply add the two individual positive probabilities: P_mix = 1/2 * |Phi_L|^2 + 1/2 * |Phi_R|^2, giving a pattern without dark interference fringes.

    3. How total probability is conserved:
    - At positions where the waves are in phase (constructive interference), Re(Phi_L* Phi_R) is positive (making P_both up to twice as large as P_mix), which cancels out the negative troughs from destructive interference. Integrated over the whole screen, the integral of Re(Phi_L* Phi_R) dX equals 0, so the integral of P_both dX = integral of P_mix dX = 1.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### QM5.4
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    #### Questions 1 & 2
    """)


@app.cell
def _(D, X_shift, a, dx, lmbd, np, x):

    d_values_4 = np.array([300, 400, 600]) * 1e-9 # m (spleetafstanden)
    theory_max_4 = lmbd * D / d_values_4
    sim_max_4 = []

    for _d in d_values_4:
        #Linkerspleet maken en normaliseren (midden op -_d/2)
        _left_edge_L = -_d/2 - a/2
        _right_edge_L = -_d/2 + a/2
        _mask_L = (x >= _left_edge_L) & (x < _right_edge_L)
        _psi_L = _mask_L / np.sqrt(np.sum(np.abs(_mask_L)**2) * dx)

        #Rechterspleet
        _left_edge_R = +_d/2 - a/2
        _right_edge_R = +_d/2 + a/2
        _mask_R = (x >= _left_edge_R) & (x < _right_edge_R)
        _psi_R = _mask_R / np.sqrt(np.sum(np.abs(_mask_R)**2) * dx)

        #Fouriertransformaties berekenen voor de linker- en rechterspleet
        _F_L = np.fft.fft(_psi_L)
        _Phi_L = np.fft.fftshift(_F_L) * dx / np.sqrt(lmbd * D)

        _F_R = np.fft.fft(_psi_R)
        _Phi_R = np.fft.fftshift(_F_R) * dx / np.sqrt(lmbd * D)

        #Kansdichtheid P_both
        _P_both = np.abs(_Phi_L + _Phi_R)**2 / 2

        #Het eerste zij-maximum rechts van X = 0 (rond lmbd*D/_d)
        _X_estimate = lmbd * D / _d
        _peak_region = (X_shift > 0.5 * _X_estimate) & (X_shift < 1.5 * _X_estimate)

        _X_region = X_shift[_peak_region]
        _P_region = _P_both[_peak_region]

        _idx_max = np.argmax(_P_region)
        sim_max_4.append(_X_region[_idx_max])

    sim_max_4 = np.array(sim_max_4)

    # 6. Tabel printen met de gemeten en theoretische positie van het eerste maximum
    print('Slit separation d (nm) | Simulated 1st max (mm) | Theoretical lambda*D/d (mm)')
    for _i in range(len(d_values_4)):
        print(f'{d_values_4[_i]*1e9:.0f} | {sim_max_4[_i]*1e3:.4f} | {theory_max_4[_i]*1e3:.4f}')


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    #### Question 3
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    - Broad envelope (a): The slit width a sets the broad envelope (which matches P_mix from QM5.3). Because each individual slit has a finite width a, waves coming from different parts of the same slit partially cancel each other out at larger angles on the screen. As a result, the individual sub-waves Phi_L and Phi_R both weaken as X increases, forming the wide envelope with first zeros at X = +- lambda*D / a.

    - Fine fringes (d): The slit separation d sets the fine fringes through the interference term Re(Phi_L* Phi_R). Because the particle emerges in a superposition of both slits separated by distance d, the path-length difference between the two sub-waves Phi_L and Phi_R changes rapidly across the screen (since d > a), producing fast constructive and destructive interference spaced by about lambda*D / d.

    - Why the maxima are slightly shifted: Exactly at X = lambdaD / d, the two sub-waves Phi_L and Phi_R are perfectly in phase, but both sub-waves have already weakened due to single-slit diffraction (so P_mix and the amplitude of Re(Phi_L* Phi_R) slope downward). Slightly closer to the center (X < lambda*D / d), the two sub-waves are nearly in phase while their individual amplitudes are still stronger, shifting the total peak of P_both slightly toward X = 0.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ##Part 3
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ###QM5.5
    """)


@app.cell
def _(P_both, X_shift, np, plt):
    #Dit is de makkelijkste manier die ik heb gevonden om met een gegeven distibutie random te genereren
    rng = np.random.default_rng(seed=42)

    weights = P_both
    probs= weights/(np.sum(weights))
    values = X_shift
    density = probs/(X_shift[1]-X_shift[0])

    rand_50 = rng.choice(values, size=50, p=probs)
    rand_500 = rng.choice(values, size=500, p=probs)
    rand_5000 = rng.choice(values, size=5000, p=probs)

    _fig, (_ax1, _ax2, _ax3) = plt.subplots(3,1,sharex=True, figsize=(10,10))
    _ax1.hist(rand_50,500,density=True,range=(-0.01,0.01),label='Histogram of samples')
    _ax2.hist(rand_500,500,density=True,range=(-0.01,0.01),label='Histogram of samples')
    _ax3.hist(rand_5000,500,density=True,range=(-0.01,0.01),label='Histogram of samples')
    _ax1.set_xlim(-0.002, 0.002)
    _ax3.set_xlabel('$X$ (m)')
    _ax1.set_ylabel(r'Probability density')
    _ax1.plot(rand_50,np.ones(len(rand_50))*1500, 'b+',markersize=3,label='50 samples')
    _ax2.plot(rand_500,np.ones(len(rand_500))*1500, 'b+',markersize=3,label='500 samples')
    _ax3.plot(rand_5000,np.ones(len(rand_5000))*1500, 'b+',markersize=3,label='5000 samples')
    _ax1.plot(X_shift, density, label='P_both(X)')
    _ax2.plot(X_shift, density, label='P_both(X)')
    _ax3.plot(X_shift, density, label='P_both(X)')
    _ax1.legend()
    _ax2.legend()
    _ax3.legend()
    plt.show()
    return density, rand_5000, rng, values


@app.cell
def _(P_mix, X_shift, density, np, plt, rand_5000, rng, values):
    weightsmix = P_mix
    probsmix= weightsmix/(np.sum(weightsmix))
    densitymix = probsmix/(X_shift[1]-X_shift[0])

    randmix_5000 = rng.choice(values, size=5000, p=probsmix)

    _fig, _ax3 = plt.subplots()
    _ax3.hist(rand_5000,500,density=True,range=(-0.01,0.01),label='Histogram of samples of Pboth')
    _ax3.hist(randmix_5000,500,density=True,range=(-0.01,0.01),label='Histogram of samples of Pmix')
    _ax3.set_xlim(-0.002, 0.002)
    _ax3.set_xlabel('$X$ (m)')
    _ax3.plot(rand_5000,np.ones(len(rand_5000))*1500, 'b+',markersize=3,label='5000 samples Pboth')
    _ax3.plot(randmix_5000,np.ones(len(rand_5000))*1500*0.9, 'b+',markersize=3,label='5000 samples Pmix')
    _ax3.plot(X_shift, density, label='P_both(X)')
    _ax3.legend()
    plt.show()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The pattern becomes visible only after a number of points, as each individual sample is indistinguishable from pure uniform randomness. Only when aggregating many samples does the pattern appear. The relative noise decreases proportionally to $1/sqrt(N)$

    A bin around a dark fringe can still have detections because the bins have a certain non-zero width. In the true probability distribution, the probability of a particle hitting a certain spot is only zero in an infinetessimaly small space (or in the limit infinetly far away). As the bins of the histogram must have an actual width, the probability of a particle hitting a certain bin will never truly be zero. In this case the bins are quite broad and so the likelyhood of striking in a bin containing a dark fringe is relatively high.

    These records do not contain information about which slit each particle went through, as doing that would observe the particle and cause the wave to collapse, resulting in the distribution of Pmix instead of Pboth.
    """)


@app.cell
def _():
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ##Part 4
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ###QM5.6
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ####Question 1
    **Just behind the mask**
    The density just behind the mask is $|\psi_\phi|^2 = |\psi_L + e^{i\phi}\psi_R|^2 /2 = (|\psi_L|^2 + |\psi_R|^2)/2 + Re(\psi_L^*\psi_Re^{i\phi})$. Since the left and right slit don't overlap, just behind the mask the cross term with the phase term is zero. This means that the density just behind the mask stays the same for every $\phi$.

    **The screen pattern**
    On the screen, however, waves from both slits interfere at a point $X$, so the cross term is no longer zero, and the interference pattern depends on $\phi$. The setup is modelled by two identical single slits displaced by $\mp d/2$, which introduces position-dependent phase factors at the screen, and an additional transparent sheet in front of the right slit:

    $$\Phi_L(X) = \Phi_0(X)\, e^{+\pi i X d/(\lambda D)}$$

    $$\Phi_R(X) = \Phi_0(X)\, e^{-\pi i X d/(\lambda D)}\, e^{i\phi}$$

    Here $\Phi_0$ is the screen amplitude of a single slit centred at $x=0$. Working out the square gives

    $$P_\phi(X) = \frac{|\Phi_L + \Phi_R|^2}{2} = |\Phi_0(X)|^2 \left[ 1 + \cos\left( \frac{2\pi X d}{\lambda D} - \phi \right) \right]$$

    Due to the cosine term the fringe pattern moves to the right with increasing $\phi$ but looks identical to the original double slit pattern when $\phi = k\cdot2\pi$  .
    At the centre of the screen, $X = 0$, the density is

    $$P_\phi(0) = |\Phi_0(0)|^2 \left( 1 + \cos\phi \right)$$

    For $\phi = 0, \pi/2, \pi$ this gives

    $$P_0(0) = 2\,|\Phi_0(0)|^2, \qquad P_{\pi/2}(0) = |\Phi_0(0)|^2, \qquad P_{\pi}(0) = 0$$
    So the brightness at X=0 decreases from $\phi = 0$ to $\phi = \pi$, as the central maximum moves to the right. From $\phi = \pi$ to $\phi = 2\pi$ it will increase again as the neighbouring maximum to the left moves towards the centre and at $\phi = 2\pi$ the original brightness is restored.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ####Question 2
    """)


@app.cell
def _(D, a, d, dx, lmbd, np, plt, x):
    #setup: double slit with a transparent sheet in fron of the right slit

    #left split (copied from part 2)
    _A_L = ((x >= -d/2 - a/2) & (x < -d/2 + a/2))
    _psi_L = _A_L / np.sqrt(np.sum(np.abs(_A_L)**2) * dx)

    #right split (copied from part 2)
    _A_R = ((x >= +d/2 - a/2) & (x < +d/2 + a/2))
    _psi_R = _A_R / np.sqrt(np.sum(np.abs(_A_R)**2) * dx)

    #total wave function
    def calc_psi_phi(phi):
        return (_psi_L + np.exp(1j*phi)*_psi_R) / np.sqrt(2)
    
    #computing densities for phi = 0, pi/2, pi
    _fig,_ax = plt.subplots(1,2)
    _dx = x[1]-x[0]

    for _phi in [0,np.pi/2,np.pi]:           
        P_behindmask = np.abs(calc_psi_phi(_phi))**2 #prob. density just behind mask
    
        Phi = _dx *1/np.sqrt(lmbd*D) * np.fft.fft(calc_psi_phi(_phi)) #applying Fourier transform 
        Phi = np.fft.fftshift(Phi)
    
        P_screen = np.abs(Phi)**2 #prob. density at the screen
        _X = np.fft.fftfreq(len(calc_psi_phi(_phi)),d=dx) * lmbd * D
        _X =np.fft.fftshift(_X)

        #plotting the results, each density with its own appropriate axes.
        _ax[0].plot(x*1e9,P_behindmask*1e-9,"o",label=rf"{_phi/np.pi} $\pi$")
        _ax[1].plot(_X*1e3,P_screen*1e-3,"o",label=rf"{_phi/np.pi} $\pi$")

    _ax[0].set_ylabel(r"$P_{mask}$ (nm$^{-1}$)")
    _ax[0].set_xlabel("x (nm)") #check unit!!!
    _ax[1].set_ylabel(r"$P_{screen}$ (mm$^{-1}$)")
    _ax[1].set_xlabel("X (mm)") #check unit!!!

    _ax[0].set_xlim(-400,400)
    _ax[1].set_xlim(-1,1)
    _ax[0].legend()
    _ax[1].legend()
    plt.tight_layout()
    plt.show()

    #checking that the probabilities integrate to 1
    _dX = _X[1]-_X[0]

    print(f"P_mask integrated is {np.sum(P_behindmask*_dx)}")
    print(f"P_screen integrated is {np.sum(P_screen*_dX)}")

    return (calc_psi_phi,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    According to the left plot, the probability density just behind the mask is indeed constant for each $\phi$ and has a nonzero value only at the slit positions. In the right plot (which is zoomed in) corresponding to the probability density at the screen, we see that the peaks indeed shift to the right with increasing phase angle.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ####Question 3
    """)


@app.cell
def _(D, calc_psi_phi, dx, lmbd, np, plt):
    # array for the phase angle phi
    phi = np.linspace(0,2*np.pi,500)    #shape (500,)

    psi_phi = calc_psi_phi(phi[:,None])    #input (500,1) converted to (500,N), which allows to calculate psi_phi for all phase angles at                                           once. Without the [:,None] indexing, it gives shape broadcasting error.
    #at X=0, f =0, thus we simply calculate psi_0 for all phase angles
    Psi_phi = 1/np.sqrt(lmbd*D) * (np.sum(psi_phi*dx,axis=1))    #wave amplitude at the screen at X=0, axis=1 makes it run over the                                                                     function only, keeping the phi index correct
    P0_phi = np.abs(Psi_phi)**2                           #probability density at the screen at X=0

    #plotting the results
    _fig,_ax = plt.subplots()
    _ax.plot(phi,P0_phi,".")
    _ax.set_xticks([0, 0.5*np.pi, np.pi, 1.5*np.pi, 2*np.pi], ["0", r"$\pi/2$", r"$\pi$", r"$3\pi/2$", r"$2\pi$"])
    _ax.set_xlabel(r"$\phi$ (rad)")
    _ax.set_ylabel(r"$P_{\phi}(0)$ ($m^{-1}$)")
    return P0_phi, phi


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The predictions are consistent with this plot, since at $\phi = \pi/2$ the probability density is half of the value at $\phi=0$ and is zero at $\phi=\pi$, and the graph falls before $\pi$ and rises again after and reaches its original value at $2\pi$.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ####Question 4

    At X_0, the paths from the two slits are equal in length, thus $\Phi_L(0)= \Phi_R(0)$.  
    $$P_{\phi}(0) = |\Phi_l(0) + e^{i\phi}\Phi_R(0)|^2 /2 = |\Phi_L(0)(1+e^{i\phi})|^2 /2 = |\Phi_L(0)|^2 |1+e^{i\phi}|^2 /2 =$$
    Using the identity $\cos(2x) = 2\cos(x)^2 -1$ with $x=\phi/2$ this becomes
    $$=|\Phi_L(0)|^2 (2+2\cos(\phi))/2 = |\Phi_L(0)|^2 4\cos(\phi/2)^2 /2 = 2|\Phi_L(0)|^2 \cos(\phi/2)^2$$
    """)


@app.cell
def _(P0_phi, Phi_L, X_shift, np, phi, plt):
    #to compare this result to the graph above, I use Phi_L(X) which was calculated in part 2 and use the index corresponding to X=0
    index_0 = np.argmin(np.abs(X_shift))
    print(X_shift[index_0]) #small check - this should print 0

    Phi0_L = Phi_L[index_0]
    analytic_P0_phi = 2*np.abs(Phi0_L)**2*np.cos(phi/2)**2

    #plotting the two graphs
    _fig,_ax = plt.subplots()
    _ax.plot(phi,analytic_P0_phi,".",label=r"analytic")
    _ax.plot(phi,P0_phi,".",label="simulated")

    #setting the x axis to show ticks in terms of pi
    _ax.set_xticks([0, 0.5*np.pi, np.pi, 1.5*np.pi, 2*np.pi], ["0", r"$\pi/2$", r"$\pi$", r"$3\pi/2$", r"$2\pi$"])
    _ax.set_xlabel(r"$\phi$ (rad)")
    _ax.set_ylabel(r"$P_{\phi}(0)$ ($m^{-1}$)")
    plt.legend()
    plt.show()

    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The two graphs overlap, which shows the simulation is in accordance with the predictions.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ####Question 5
    """)


@app.cell
def _(D, X_shift, calc_psi_phi, dx, lmbd, np, plt, x):
    #multiplying the whole slit wavefunction by a global phase, and using a fixed value for phi to compare the two results
    chi = np.pi/4 #arbitrary global phase angle which is nonzero and not multiple of 2pi

    #wave function with fixed phi value
    psi_fixed = calc_psi_phi(np.pi)     #behind the mask
    Psi_fixed = np.fft.fftshift(np.fft.fft(psi_fixed) * dx/np.sqrt(lmbd*D)) #at the screen
                            
    #prob density just behind the mask with the global phase
    psi_phi_global = np.exp(1j*chi)*psi_fixed #indexing with None to prevent shape broadcasting error
    Pmask_global_phi = np.abs(psi_phi_global)**2

    #prob density at the screen with the global phase
    Psi_phi_global = np.fft.fft(psi_phi_global)*dx / np.sqrt(lmbd*D)
    Psi_phi_global = np.fft.fftshift(Psi_phi_global)

    Pscreen_global_phi = np.abs(Psi_phi_global)**2

    #plotting results
    _fig,_ax = plt.subplots(1,2)
    _ax[0].plot(x*1e9,np.abs(psi_fixed)**2 * 1e-9,"-", label=" without global phase")
    _ax[0].plot(x*1e9,Pmask_global_phi*1e-9,"--",label="with global phase")
    _ax[0].set_xlabel("x (nm)")
    _ax[0].set_ylabel(r"$P_{\pi}$ behind mask (nm$^{-1}$)")
    _ax[0].set_xlim(-400,400)
    _ax[0].legend()

    _ax[1].plot(X_shift*1e3,np.abs(Psi_fixed)**2 * 1e-3,"-",label="without global phase")
    _ax[1].plot(X_shift*1e3,Pscreen_global_phi * 1e-3,"--",label="with global phase")
    _ax[1].set_xlabel("X (mm)")
    _ax[1].set_ylabel(r"$P_{\pi}$ at screen (mm$^{-1}$)")    
    _ax[1].set_xlim(-2,2)
    _ax[1].legend()
    plt.tight_layout()
    plt.show()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The densities with and without a global phase factor overlap, so the global phase factor $\chi$ has no effect on the resulting diffraction pattern.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ####Question 6
    The density just behind the mask loses the relative phase between the two slits, because it is constant for all $\phi$. On the screen the two waves overlap, and their relative phase determines whether they interfere destructively or constructively.

    **Dark Centre**
    At X=0, the path lengths from both slits are equal, thus $\Phi_L(0) = \Phi_R(0)$ and only the relative phase $\phi$ determines how they interfere. At an odd multiple of $\pi$ the wave amplitudes cancel, causing a dark centre.

    **The Unchanged Envelope**
    The envelope $|\Phi_0(X)|^2$ is the diffraction pattern of a single slit, and depens only on its width $a$. The transparent plate in front of the right slit does not alter $a$. The introduced phase e$^{i\phi}$ only shifts the envelope to the side.

    **Global Phase**
    The global phase e$^{i\chi}$ multiplies both wavefunctions equally, so their relative phase and every density is unchanged.
    """)


if __name__ == "__main__":
    app.run()
