#%%

"Prune : 23/02/2026"
"Objectives : Algorithm for dissolution part of widening tube modeling"


# Import dependency packages

import math
import numpy as np
from chemistry_properties import ChemistryProperties
# from scipy.optimize import minimize
from chemistry_funtions import *
import time

#%%
def array_to_save_history(it_max,cn_geometry):
      sh_numb_history=np.empty((it_max,cn_geometry.Nt))
      c_history=np.empty((it_max,cn_geometry.Nt))
      F_history=np.empty((it_max,cn_geometry.Nt))
      delta_c_history=np.empty((it_max,cn_geometry.Nt))
      delta_d_history=np.empty((it_max,cn_geometry.Nt))
      d_history=np.empty((it_max,cn_geometry.Nt))
      Q_history=np.empty((it_max,cn_geometry.Nt))
      y_history=np.empty((it_max,cn_geometry.Np))
      Re_history=np.empty((it_max,cn_geometry.Nt))
      return (sh_numb_history,c_history,F_history,delta_c_history,delta_d_history,d_history,Q_history,y_history,Re_history)

def algo_chemestry(it,dl,dt,Q_opti,Re_opti,cn_geometry,sh_numb_history,c_history,F_history,delta_c_history,delta_d_history,d_history):
      start_time=time.time()
      # Conversion from m to cm
      d_history[it]=cn_geometry['throat.diameters']*100
      Q_old=Q_opti*10**6
      dl=100*dl
      # sh_numb_history[it,Re_opti[:]<2300]=Sh_lam_number(Re_opti[:]<2300)
      # sh_numb_history[it,Re_opti[:]>=2300]=Sh_turb_number(Re_opti[:]>=2300)

      # Array to save the result and update the cn_geometry
      new_d=np.zeros((cn_geometry.Nt))

      # First throat indice : entrance of conduit
      j=0
      
      # Sherwood number
      if Re_opti[it,j]<2300:
            sh_numb_history[it,j]=Sh_lam_number(Re_opti[j])
      else:
            sh_numb_history[it,j]=Sh_turb_number(Re_opti[j])

      # Input calcium concentration
      c_history[it,j]=chemistry_properties.c_0

      # Dissolution rate
      if Re_opti[j]<2300:
            F_history[it,j]=F_lam_function(c_history[it,j],d_history[it,j],sh_numb_history[it,j])
      else:
            F_history[it,j]=F_turb_function(c_history[it,j],d_history[it,j],sh_numb_history[it,j])
      
      # Concentration differantial
      delta_c_history[it,j]=concentration_diff_function(F_history[it,j],d_history[it,j],dl,Q_old[j])

      # Wedining diameter
      delta_d_history[it,j]=tube_increase_diameter_function(F_history[it,j],Q_old[j],delta_c_history[it,j],dt,d_history[it,j])

      # Update of the diameter along the current throat
      new_d[j]=d_history[it,j]+delta_d_history[it,j]

      j+=1
      while j<=len(new_d):
            # Sherwood number
            if Re_opti[it,j]<2300:
                  sh_numb_history[it,j]=Sh_lam_number(Re_opti[j])
            else:
                  sh_numb_history[it,j]=Sh_turb_number(Re_opti[j])
            
            # Input calcium concentration in the throat
            c_history[it,j]=c_history[it,j-1]+delta_c_history[it,j-1]

            # Dissolution rate
            if Re_opti[j]<2300:
                  F_history[it,j]=F_lam_function(c_history[it,j],d_history[it,j],sh_numb_history[it,j])
            else:
                  F_history[it,j]=F_turb_function(c_history[it,j],d_history[it,j],sh_numb_history[it,j])
            
            # Concentration differantial
            delta_c_history[it,j]=concentration_diff_function(F_history[it,j],d_history[it,j],dl,Q_old[j])

            # Wedining diameter
            delta_d_history[it,j]=tube_increase_diameter_function(F_history[it,j],Q_old[j],delta_c_history[it,j],dt,d_history[it,j])

            # Update of the diameter along the current throat
            new_d[j]=d_history[it,j]+delta_d_history[it,j]

            j+=1
      
      end_time=time.time()
      print(f'Chemistry iteration {it} is complete in', end_time-start_time,'s.')
      new_d=new_d*0.01
      return (new_d,sh_numb_history,c_history,F_history,delta_c_history,delta_d_history,d_history)
# %%
