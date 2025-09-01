import numpy as np

class SmallAnderson:
    def __init__(self, m=6, beta=1.0):
        self.m = m
        self.beta = beta
        self.x_hist = []   # past iterates (mu vectors)
        self.f_hist = []   # past residuals

    def push(self, x, f):
        self.x_hist.append(x.copy())
        self.f_hist.append(f.copy())
        if len(self.x_hist) > self.m:
            self.x_hist.pop(0); self.f_hist.pop(0)

    def mix(self):
        k = len(self.f_hist)
        if k == 1:
            return self.x_hist[-1] - self.beta * self.f_hist[-1]

        # residual differences (columns)
        F = np.column_stack([
            self.f_hist[i+1].flatten() - self.f_hist[i].flatten()
            for i in range(k-1)
        ])

        # last residual difference
        df = self.f_hist[-1].flatten() - self.f_hist[-2].flatten()

        # solve least squares: F * gamma ≈ df
        try:
            gamma, *_ = np.linalg.lstsq(F, df, rcond=None)
            # coefficients for combination
            alpha = np.append(gamma, 1 - np.sum(gamma))

            # combine past x’s
            x_comb = np.zeros_like(self.x_hist[0])
            for a, x in zip(alpha, self.x_hist[-len(alpha):]):
                x_comb += a * x

            # damping step
            return x_comb - self.beta * self.f_hist[-1]
        except np.linalg.LinAlgError:
            return self.x_hist[-1] - self.beta * self.f_hist[-1]
