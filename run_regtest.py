"""Run the deterministic regression check (takes about 30 seconds)."""
import sys, os, warnings
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analysis.monte_carlo import run_regression_test
run_regression_test()
