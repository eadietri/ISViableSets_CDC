# ISViableSets_CDC

This repository accompanies the paper submitted to CDC: "Importance Sampling for Statistical Certification of Viable Initial Sets".
 

 # Installation 
<pre>git clone https://github.com/eadietri/ISViableSets_CDC.git
</pre>

<pre>python -m venv venv
source venv/bin/activate
</pre>

<pre>pip install -e .
</pre>

# Run Instructions
**ACC**
<pre> python3 examples/acc/acc_example.py
</pre>


| Function | Description |
|---|---|
| `find_failure_set()` | Learns the GP, extracts the failure set, and plots both |
| `epsilon_visualization()` | Generates convergence plots for PAC bounds across different values of `alpha` and random test set quantities |

---

**Quadrotor**
<pre> python3 examples/quadrotor/quadrotor_example.py
</pre>


| Function | Description |
|---|---|
| `find_failure_set()` | Learns the GP, extracts the failure set, and plots both |
| `estimate_true_failure_probability()` | Uses large Monte Carlo sampling to estimate the true failure probability  |
| `epsilon_visualization()` | Generates convergence plots for PAC bounds across different values of `alpha` and random test set quantities |

---