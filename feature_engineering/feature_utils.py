
"""
Reusable Feature Engineering Utilities
"""

import numpy as np
import pandas as pd


def calculate_mean(series):
    return series.mean()


def calculate_std(series):
    return series.std()


def calculate_min(series):
    return series.min()


def calculate_max(series):
    return series.max()


def calculate_rms(series):
    return np.sqrt(np.mean(np.square(series)))


def calculate_median(series):
    return series.median()
