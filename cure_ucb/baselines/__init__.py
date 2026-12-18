"""Factories for the nine baselines in Section 6."""
from .et_swgts import Gamma_ET_SWGTS
from .r_ed_ae import R_ed_AE
from .r_ed_ucb import R_ed_UCB
from .rexp3 import Rexp3
from .ser4 import Ser4
from .sw_klucb import SW_KL_UCB
from .sw_ts_eff import SW_TS_eff
from .sw_ucb_eff import SW_UCB_eff
from .ti_ucb import TI_UCB

POLICIES = {
    "red": R_ed_UCB,
    "redae": R_ed_AE,
    "swgts": Gamma_ET_SWGTS,
    "ti": TI_UCB,
    "swucb": SW_UCB_eff,
    "swkl": SW_KL_UCB,
    "swts": SW_TS_eff,
    "ser4": Ser4,
    "rexp3": Rexp3,
}


def make_policy(key, task):
    if key == "red" and task == "xsum":
        return R_ed_UCB(window_factor=4, initial=4, sigma=0.01)
    return POLICIES[key]()
