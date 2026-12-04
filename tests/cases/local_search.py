import ypea

CASES = {
    "HillClimbing": (lambda **k: ypea.HillClimbing(**k), 1e-12),
    "HillClimbing-best": (lambda **k: ypea.HillClimbing(improvement="best", **k), 1e-12),
    "HillClimbing-gaussian": (lambda **k: ypea.HillClimbing(real_moves="gaussian", **k), 1e-10),
    "TabuSearch": (lambda **k: ypea.TabuSearch(**k), 10.0),
    "VNS": (lambda **k: ypea.VNS(**k), 1e-12),
    "VNS-general": (lambda **k: ypea.VNS(variant="general", **k), 1e-12),
    "VNS-reduced": (lambda **k: ypea.VNS(variant="reduced", **k), 30.0),
    "TabuSearch-gaussian": (lambda **k: ypea.TabuSearch(real_moves="gaussian", **k), 10.0),
    "VNS-gaussian": (lambda **k: ypea.VNS(real_moves="gaussian", **k), 1e-10),
    "ILS": (lambda **k: ypea.ILS(**k), 1e-10),
    "ILS-lsmc": (lambda **k: ypea.ILS(acceptance="lsmc", **k), 1e-10),
    "ILS-gaussian": (lambda **k: ypea.ILS(real_moves="gaussian", **k), 1e-10),
}
POP_SIZE = dict.fromkeys(CASES, 1)  # one current solution
# coordinate moves with a fixed step (TS) or long descents (VNS, ILS) stall on the diagonal boundary x + y = 2
CONSTRAINED = {"TabuSearch": 1.01, "VNS": 0.9, "VNS-general": 0.9, "VNS-reduced": 2.5, "ILS": 0.9, "ILS-lsmc": 0.9}
