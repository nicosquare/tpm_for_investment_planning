"""Helper package for the TEP notebooks (TEP_Unified.ipynb, TEP_Unified_markdown.ipynb, TEP_Garver6y_Renewables_Demo.ipynb
and TEP_Garver6y_MATPOWER_SPN.ipynb).

One file per concern, each short enough to read in one sitting:

    solver.py             start Gurobi once, say which licence is in use, hand out models
    plots.py              the seaborn theme and the network drawing used everywhere
    paper1_garver1970.py  the Garver6 data of [G70], table by table, with page numbers
    paper2_mmv16.py       the Garver6y data of [MMV16], table by table, with page numbers
    tep_milp.py           expansion planning as a MILP (binary circuits, big-M Ohm's law), branch-and-bound by hand
    scenarios.py          scenarios of demand, solar and wind; the operating problem with shedding; scenario MILPs
    spn.py                a sum-product network from scratch (nodes, exact evaluation, LearnSPN)
    spn_milp.py           the SPN inside the planning MILP: SPN-Max and SPN-Piecewise encodings, the chance-constrained plan
"""
