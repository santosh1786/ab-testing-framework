"""A/B Testing Framework demo."""

import numpy as np
from src.tests import ABTest


def main():
    np.random.seed(42)
    control = np.random.normal(10.0, 2.0, 1000)
    treatment = np.random.normal(10.5, 2.0, 1000)

    test = ABTest(control, treatment)
    results = test.summary()

    print("=== A/B Test Results ===")
    print(f"Control mean:   {results['control_mean']:.4f}")
    print(f"Treatment mean: {results['treatment_mean']:.4f}")
    print(f"Lift:           {results['lift']:.2f}%")
    print(f"P-value:        {results['p_value']:.6f}")
    print(f"Significant:    {results['significant']}")
    print(f"Effect size:    {results['effect_size']:.4f}")


if __name__ == "__main__":
    main()
