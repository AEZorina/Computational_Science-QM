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
    ##Deel 1
    """)


@app.cell
def _(np, plt):
    #defining constants
    D = 2 #m
    lmbd = 50e-12 #m
    a = 100e-9 #m
    d = 400e-9 #m

    #defining a range to plot X
    X0 = np.linspace(-lmbd*D/a,lmbd*D/a,1000)

    #defining a function for P1
    def P1(X):
        return a/(lmbd*D)* ((np.sin(np.pi*a*X/(lmbd*D))*D*lmbd/(np.pi*a*X)))**2

    P1 = P1(X0)

    _fig,_ax = plt.subplots()
    _ax.plot(X0,P1)
    _ax.set_xlabel("X (m)")
    _ax.set_ylabel("P1")
    _ax.ticklabel_format(axis='x', style='sci', scilimits=(0, 0))
    plt.show()
    return D, P1, X0, a, lmbd


@app.cell
def _(a, np):
    dx = 1e-9 #m
    Lx = 32e-6 #m
    N = int(Lx/dx)+1 #adding one due to rounding off so the dimensions match

    #making aperture function which is one 
    x = np.arange(-Lx/2,Lx/2,dx)
    psi_0 = 1/np.sqrt(a) * (x<a/2) * (x>-a/2) #intervals smaller or equal
    # the integral of |A|^2 is a

    sum = np.sum(psi_0*dx)
    #sum = scipy.integrate.simpson(psi_0,x)
    print(f"The sum is {sum}, thus the psi_0 is normalised")
    return N, dx, psi_0


@app.cell
def _(D, N, P1, X0, dx, lmbd, np, plt, psi_0, scipy):
    #taking fourier transform of psi_0
    F = np.fft.fft(psi_0)
    f = np.fft.fftfreq(N,dx)

    X = lmbd*D*f
    #defining function for P
    def P(x,dx):
        return ((dx)**2/(lmbd*D)) * np.abs(F)**2

    #calculating and normalising P, according to simpson integral of non-normalised P
    P = P(X,dx)
    P_shift = np.fft.fftshift(P)
    #P_shift *= 1e-7

    # f_shift = np.fft.fftshift(f)
    # X_shift = lmbd*D*f_shift
    X_shift = np.fft.fftshift(X)

    _fig,_ax = plt.subplots()
    _ax.plot(X_shift*10**3,P_shift,label="P (x)") #multiplying with a 1000 to convert to mm
    _ax.plot(X0*10**3 , P1, label="P1(x)")
    _ax.set_xlabel("X (mm)")
    _ax.set_ylabel("P")
    _ax.ticklabel_format(axis='x', style='sci', scilimits=(0, 0))
    # _ax.set_xlim(-4,4)
    _ax.legend()
    plt.show()

    P_integral = scipy.integrate.simpson(P_shift,X_shift)
    print(f"{P_integral:.2e}")


app._unparsable_cell(
    r"""
    a2 = np.array([50,100,200])*1e-9 #m

    # #putting previous code in for loop to plot the P functions for various a 
    # for _a in a2:
    #     psi0_2 = 1/a * (x<_a/2) * (x>-_a/2)

    #     F2 = np.fft.fft(psi0_2)
    #     f2 = np.fft.fftfreq(N,dx)

    #     X2 = lmbd*D*f
    #     P2 = P(X2,dx)
    #     P_shift2 = np.fft.fftshift(P)
    #     P_shift2 *= 1e-7

    #     _fig,_ax = plt.subplots()
    #     _ax.plot(X_shift*10**3,P_shift2,label=f"P (x), a={_a}") #multiplying with a 1000 to convert to mm
    #     _ax.plot(X0*10**3 , P1, label="P1(x)")
    #     _ax.set_xlabel("X (mm)")
    #     _ax.set_ylabel("P")
    #     _ax.ticklabel_format(axis='x', style='sci', scilimits=(0, 0))
    #     # _ax.set_xlim(-4,4)
    #     _ax.legend()

    # plt.show()

    def calcP(a, Lx, dx, lmbd):
        N = int(Lx/dx)+1 #adding one due to rounding off so the dimensions match
        #making aperture function which is one 
        x = np.arange(-Lx/2,Lx/2,dx)
        psi_0 = 1/np.sqrt(a) * (x<=a/2) * (x>=-a/2) #make intervals smaller or equal
        #taking fourier transform of psi_0
        F = np.fft.fft(psi_0)
        f = np.fft.fftfreq(N,dx)
    
        X = lmbd*D*f
        #defining function for P
        def P(x,dx):
            return ((dx)**2/(lmbd*D)) * np.abs(F)**2
    
        #calculating and normalising P, according to simpson integral of non-normalised P
        P = P(X,dx)
        P_shift = np.fft.fftshift(P)
    
        # f_shift = np.fft.fftshift(f)
        # X_shift = lmbd*D*f_shift
        X_shift = np.fft.fftshift(X)
        return P_shift, X_shift

    # P_shift_final= np.empty(len(a2))

    # for _i in range(len(a2)):
    #     P_calc, X_calc = calcP(a2[_i], Lx, dx, lmbd)
    #     P_shift_final[_i] = P_calc
    #     X_shift_final[_i] = X_calc

    P_shift_50, X_shift_50 = calcP(a2[0], Lx, dx, lmbd)
    P_shift_100, X_shift_100 = calcP(a2[1], Lx, dx, lmbd)
    P_shift_200, X_shift_200 = calcP(a2[2], Lx, dx, lmbd)

    _fig,_ax = plt.subplots()
    _ax.plot(X_shift,P_shift,label="P (x)") #multiplying with a 1000 to convert to mm
    _ax.plot(X_shift_50,P_shift_50, label= "P (x) bij 50 pm")
    _ax.plot(X_shift_100,P_shift_100, label= "P (x) bij 100 pm")
    _ax.plot(X_shift_200,P_shift_200, label= "P (x) bij 200 pm")
    _ax.set_xlim(-0.005,0.005)
    _ax.set_xlabel("X (mm)")
    _ax.set_ylabel("P")
    _ax.ticklabel_format(axis='x', style='sci', scilimits=(0, 0))
    _ax.legend()
    plt.show()

    def rootfind(a,b,func, epsilon):
            if func(a)*func(b)>0:
            print('The function does not have a root in the given interval')
        else:
            print('The function has a root in the given interval, continuing...')
            error=1
            while error>epsilon:
                xsol=0.5*(a+b)
                if func(a)*func(xsol)<0:
                    b=xsol
                else:
                    a=xsol
                error=0.5*np.abs(a-b)
                print('{:.2e}|{:.2e}|{:.2e}|{:.2e}'.format(a, b, xsol, error))
        xsol=(a+b)/2
        return xsol, error

    a=np.array([1,])
    b= np.array()
    """,
    name="_",
)


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
