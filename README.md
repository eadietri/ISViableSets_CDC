# ISViableSets_CDC

This repository accompanies the paper submitted to CDC: "Importance Sampling for Statistical Certification of Viable Initial Sets". A Docker image of the project is also available at https://doi.org/10.24433/CO.0191384.v1.
 

 # Installation 
<pre>git clone https://github.com/eadietri/ISViableSets_CDC.git
cd ISViableSets_CDC
</pre>

<pre>
python -m venv venv
</pre>

**Activate the virtual environment**
<pre>
# Linux / macOS
source venv/bin/activate

# Windows
venv\Scripts\activate
</pre>

**Install packages**
<pre>
pip install -e .
</pre>


# Run Instructions
**ACC**
<pre> 
python examples/acc/acc_example.py
</pre>


| Function | Description |
|---|---|
| `find_failure_set()` | Learns the GP, extracts the failure set, and plots both |
| `epsilon_visualization()` | Generates convergence plots for PAC bounds across different values of `alpha` and random test set quantities |

---

**Quadrotor**
<pre> python examples/quadrotor/quadrotor_example.py
</pre>


| Function | Description |
|---|---|
| `find_failure_set()` | Learns the GP, extracts the failure set, and plots both |
| `estimate_true_failure_probability()` | Uses large Monte Carlo sampling to estimate the true failure probability  |
| `epsilon_visualization()` | Generates convergence plots for PAC bounds across different values of `alpha` and random test set quantities |

---
