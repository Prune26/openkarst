#%%
"Prune : 24/02/2026"
"Objectives : general algorithm combining chemistry and openKARST"


# Import of packages
import os # file management
import openpnm as op # porous medium graph
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
import matplotlib.animation as animation
from scipy.interpolate import interp1d
from scipy.integrate import odeint
import math
import pandas as pd
from datetime import datetime # for timestamp
import time

# openKARST
from openkarst.network_generation import compute_conduit_lengths
from openkarst.models import FlowSimulation

# Speleogenesis
from chemistry_properties import ChemistryProperties
from algo_chemistry import *

#%%
chemistry_properties = {
      'c_0': 0,
      'c_eq': 2*10**-6,
      'order_n': 4,
      'D_lam': 10**-5,
      'k_1': 4*10**-11,
      'k_sw': 0.9,
      'T': 10,
      'rho_Ca': 2.7,
}

physical_properties = {
   'water_density': 1000,        # kg/m^3
   'gravity': 9.81,              # m/s^2
   'dynamic_viscosity': 0.001,   # Pa.s (kg/m.s)
   'geometry_channel': False,    # Channel geometry for analytical solutions (Default False)
   'channel_type': 'finite',   # 'infinite' for infinitely wide channel, 'finite' for defined width
   'channel_width': 0.0002,         # Width of the channel (only used if channel_type is 'finite')
}

solver_settings = {
   'relaxation_factor': 0.6,    # Dimensionless
   'max_iterations': 20,        # Maximum Picard iterations
   'picard_depth_tol': 1e-7,    # Picard depth tolerance (meters)
   'ss_rel_l2tol': 1e-6,        # L2 tolerance for steady-state
   'ss_rel_madtol': 1e-7,        # Median tolerance for steady-state
}

simulation_settings = {
   'min_waterdepth': 1e-9,      # Minimum water depth (meters)
   'min_flowrate': 1e-12,        # Minimum flow rate (m^3/s)
   'courant': 0.8,               # Courant number
   'adaptive_timesteps': False,   # Use adaptive timestepping
   'dt_init': 0.005,             # Initial (or constant) timestep (seconds)
   'dt_max': 1.0,                # Maximum allowable time step
   'steady_state': True,         # Steady-state (True) or transient (False)
   't_max': 1000.0,              # Maximum time for transient simulations (seconds)
   'print_info_interval': 1000,     # Print info every # time steps
}

output_settings = {
   'output_interval': 0.1,
   'time': True,
   'time_step_size': True,
   'flowrates': True,
   'water_depths': True,
   'l2_norms': True,
   'convergence_fails': True,
   'reynolds_numbers': True,
}

#%%
# Setup output directories and filenames + logging settings
now=datetime.now()
timestamp_day = now.strftime("%Y_%m_%d") # folder with date
timestamp_second = now.strftime("%H_%M_%S") # folder with date

os.makedirs("Output", exist_ok=True) # create output directory if it doesn't exist

out_dir = os.path.join("Output", timestamp_day,timestamp_second)
os.makedirs(out_dir, exist_ok=True) # create output directory with the date of the day if it doesn't exist

flow_dir = os.path.join(out_dir, "Flow")
os.makedirs(flow_dir, exist_ok=True) # create results directory if it doesn't exist

chemistry_dir = os.path.join(out_dir, "Chemistry")
os.makedirs(chemistry_dir, exist_ok=True)

plot_dir = os.path.join(out_dir, "Figures")
os.makedirs(plot_dir, exist_ok=True)

timestamp_file = now.strftime("%Y%m%d_%H%M%S") # timestamp for filename

logging_settings = {
   'base_dir': os.path.dirname(os.path.abspath(__file__)), # base_dir = os.path.dirname(os.path.abspath(__file__))
   'log_file': 'simulation.log'
}
#%%
# Setup for the flowrate calculation at the first iteration
# Hydraulic geometry, boundaries conditions, initial conditions

# Initialisation of the pointeur of iteration : it
it = 0 # initial iteration of general code (different from flow timestep)
it_max = 10 # maximum of general iteration [-]
dt = 100 # timestep [years]

# Create network object using OpenPNM
dl = 0.1 # Constant spacing between nodes : 0.1m=10cm
i_0=0.05 # hydraulic gradient [-]
d_0=0.0002 # initial diameter [m]
L=1000 # length of model [m]

# 1D network : 1 dimension of shape is different of 1
cn_geometry = op.network.Cubic(shape=[L/dl, 1, 1], connectivity=6, spacing=dl)

# Compute conduit lengths using the utility function
cn_geometry = compute_conduit_lengths(cn_geometry)

# Assign conduit properties : iteration 0 : initial properties
cn_geometry['throat.diameters'] = d_0 # m = 0.02 cm = 0.2 mm
cn_geometry['throat.epsilon'] = 0.015*d_0 # = 1.5% of diameter # up for discussion = 0.000003m

# Create flow network object
flow_network = FlowSimulation(cn_geometry,
                              physical_properties = physical_properties,
                              solver_settings = solver_settings,
                              simulation_settings = simulation_settings,
                              logging_settings = logging_settings)


# SET INITIAL CONDITIONS : timestep initial
initial_Q = np.full(cn_geometry.Nt, 0.0, dtype=float) # Initial flows at each conduit (Nt throats) for d=0.0002 -> q=e-8/-9
initial_y=np.full(cn_geometry.Np,np.arange(cn_geometry['throat.diameters'][-1]+0.00005,i_0*dl*cn_geometry.Np+cn_geometry['throat.diameters'][-1]+0.00005,i_0*dl)[::-1],dtype=float)

flow_network.set_initial_conditions(initial_Q, initial_y)

# SET BOUNDARY CONDITIONS : all timestep
head_left = i_0*cn_geometry.Np*dl # 50m of head at left node
water_depth = d_0+0.00005 # Water depth in m at right node = d of right node # to conserve under pressure flow

# Apply constant water depth at right nodes
flow_network.set_waterdepth_BC(
      nodes=[0,9999],
      values=[head_left,water_depth]
)
#%%

# Calculation of flowrate with openKARST
results=flow_network.run_simulation(desired_outputs=output_settings)

#%%
# juste pour sauvegarder avant de partir
Q_history[it,:]=results['flowrates'][-1,:]
y_history[it,:]=results['water_depths'][-1,:]
Re_history[it,:]=results['reynolds_numbers'][-1,:]

variable='Q'
filepath = os.path.join(flow_dir,f"{variable}_hist_{timestamp_file}.csv")
np.save(filepath,Q_history)

variable='y'
filepath = os.path.join(flow_dir,f"{variable}_hist_{timestamp_file}.csv")
np.save(filepath,y_history)
variable='Re'
filepath = os.path.join(flow_dir,f"{variable}_hist_{timestamp_file}.csv")
np.save(filepath,Re_history)
#%%

plt.plot(Q_history[-1])
#%%

plt.plot(y_history[-1])

#%%

plt.plot(Re_history[-1])
#%%
# Initialisation of array results
sh_numb_history,c_history,F_history,delta_c_history,delta_d_history,d_history,Q_history,y_history,Re_history = array_to_save_history(it_max,cn_geometry)

# Retrieving results in array format
Q_history[it,:]=results['flowrates'][-1,:]
y_history[it,:]=results['water_depths'][-1,:]
Re_history[it,:]=results['reynolds_numbers'][-1,:]

distances=np.arange(len(Q_history[0]))*dl
distances_nodes=np.arange(len(y_history[0]))*dl

# Calculation of the diameter widening
new_d,sh_numb_history,c_history,F_history,delta_c_history,delta_d_history,d_history = algo_chemestry(it,dl,dt,Q_history[it,:],Re_history[it,:],cn_geometry,sh_numb_history,c_history,F_history,delta_c_history,delta_d_history,d_history)

#%%
it+=1
while it<=it_max:
      cn_geometry['throat.diameters']=new_d
      flow_network = FlowSimulation(cn_geometry,
                                    physical_properties = physical_properties,
                                    solver_settings = solver_settings,
                                    simulation_settings = simulation_settings,
                                    logging_settings = logging_settings)
      initial_Q = np.full(cn_geometry.Nt, np.mean(Q_history[it,:]), dtype=float)
      initial_y = y_history[it,:]
      water_depth = new_d[-1]+0.00005
      flow_network.set_waterdepth_BC(
            nodes=[0,9999],
            values=[head_left,water_depth]
      )
      flow_network.set_initial_conditions(initial_Q, initial_y)
      results=flow_network.run_simulation(desired_outputs=output_settings)
      Q_history[it,:]=results['flowrates'][-1,:]
      y_history[it,:]=results['water_depths'][-1,:]
      Re_history[it,:]=results['reynolds_numbers'][-1,:]

      new_d,sh_numb_history,c_history,F_history,delta_c_history,delta_d_history,d_history = algo_chemestry(it,dl,dt,Q_history[it,:],Re_history[it,:],cn_geometry,sh_numb_history,c_history,F_history,delta_c_history,delta_d_history,d_history)
      it+=1

#%%
# Save each history of variable

# Flow variables
variable='d'
filepath = os.path.join(flow_dir,f"{variable}_hist_{timestamp_file}.csv")
np.save(filepath,d_history)

variable='Q'
filepath = os.path.join(flow_dir,f"{variable}_hist_{timestamp_file}.csv")
np.save(filepath,Q_history)

variable='y'
filepath = os.path.join(flow_dir,f"{variable}_hist_{timestamp_file}.csv")
np.save(filepath,y_history)

variable='Re'
filepath = os.path.join(flow_dir,f"{variable}_hist_{timestamp_file}.csv")
np.save(filepath,Re_history)

# Chemistry variables
variable='Sh'
filepath = os.path.join(chemistry_dir,f"{variable}_hist_{timestamp_file}.csv")
np.save(filepath,sh_numb_history)

variable='c'
filepath = os.path.join(chemistry_dir,f"{variable}_hist_{timestamp_file}.csv")
np.save(filepath,c_history)

variable='F'
filepath = os.path.join(chemistry_dir,f"{variable}_hist_{timestamp_file}.csv")
np.save(filepath,F_history)

variable='delta_c'
filepath = os.path.join(chemistry_dir,f"{variable}_hist_{timestamp_file}.csv")
np.save(filepath,delta_c_history)

variable='delta_d'
filepath = os.path.join(chemistry_dir,f"{variable}_hist_{timestamp_file}.csv")
np.save(filepath,delta_d_history)


#%%

# Plot
# %%
