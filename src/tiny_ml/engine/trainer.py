import numpy as np

class CMAES:
    """Representation of the updater which updates the parameters of a MLP using CMA-ES.

    This updater is responsible for updating the parameters of a MLP using CMA-ES.
    It is a simple CMA-ES that takes in the parameters of the MLP and updates them using CMA-ES.
    The parameters are then used to determine the weight of the edge between the two nodes.
    """

    _TOP_N_AGENTS = 10
    def _init__(self, mu: tuple[float, ...], sigma: float, C: np.ndarray) -> None:
        self._mu = mu
        self._sigma = sigma
        self._C = C

    def update(self, scored_agents_theta: list[tuple[float, ...]]) -> None:
        # update mu
        self._mu = np.mean(scored_agents_theta[0:self._TOP_N_AGENTS], axis=0)
        #  update sigma
        self._sigma = np.std(scored_agents_theta[0:self._TOP_N_AGENTS], axis=0)
        #  update the convariance matrix C
        self._C = np.cov(scored_agents_theta[0], rowvar=False)

    def get_best_agent(self) -> tuple[float, ...]:
        return self._mu

    def draw_new_agent(self) -> tuple[float, ...]:
        return np.random.multivariate_normal(self._mu, self._C)
