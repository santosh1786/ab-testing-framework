"""Statistical testing utilities."""

import numpy as np
from scipy import stats


class ABTest:
    def __init__(self, control, treatment, alpha=0.05):
        self.control = np.array(control)
        self.treatment = np.array(treatment)
        self.alpha = alpha

    def t_test(self):
        stat, p_value = stats.ttest_ind(self.control, self.treatment)
        return {"statistic": stat, "p_value": p_value, "significant": p_value < self.alpha}

    def mann_whitney(self):
        stat, p_value = stats.mannwhitneyu(self.control, self.treatment, alternative="two-sided")
        return {"statistic": stat, "p_value": p_value, "significant": p_value < self.alpha}

    def effect_size(self):
        pooled_std = np.sqrt((self.control.std()**2 + self.treatment.std()**2) / 2)
        cohens_d = (self.treatment.mean() - self.control.mean()) / pooled_std
        return cohens_d

    def power_analysis(self, effect_size=0.5, n=None):
        from scipy.stats import norm
        if n is None:
            n = len(self.control)
        z_alpha = norm.ppf(1 - self.alpha / 2)
        z_power = effect_size * np.sqrt(n / 2) - z_alpha
        power = norm.cdf(z_power)
        return power

    def summary(self):
        t_result = self.t_test()
        return {
            "control_mean": self.control.mean(),
            "treatment_mean": self.treatment.mean(),
            "lift": (self.treatment.mean() - self.control.mean()) / self.control.mean() * 100,
            "p_value": t_result["p_value"],
            "significant": t_result["significant"],
            "effect_size": self.effect_size(),
        }
