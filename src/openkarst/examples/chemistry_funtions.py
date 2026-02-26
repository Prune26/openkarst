#%%

"Prune : 23/02/2026"
"Objectives : chemistry function definitions for the chemitry and general algorithm. Each variables are in cm"


# Import dependency packages

import math
from chemistry_properties import ChemistryProperties
from scipy.optimize import minimize

# Define constants

chemistry_properties = (ChemistryProperties)
# c_0 / c_eq / order_n / D_lam / k_1

k_n = chemistry_properties.k_1*(1-chemistry_properties.k_sw)**(1-chemistry_properties.order_n)
c_sw = chemistry_properties.k_sw*chemistry_properties.c_eq

rho = 1
eta = 1.2*10**-2
nu = eta / rho
Sc = eta / (rho*chemistry_properties.D_lam)

#%%

# Sherwood number

def Sh_lam_number(Re):
      f_lam=Re/64
      Sh=(f_lam/8)*(Re-1000)*Sc / (1+12.7*math.sqrt(f_lam/8)*(Sc**(2/3)-1))
      return Sh

def Sh_turb_number(Re,d,epsilon):
      def f_function(f):
            return 1/math.sqrt(f)+2*math.log10(epsilon/(3.7*d) + 2.51/(Re*math.sqrt(f)))
      res = minimize(f_function,x0=1)
      f_turb= res.x[0]
      Sh=(f_turb/8)*(Re-1000)*Sc / (1+12.7*math.sqrt(f_turb/8)*(Sc**(2/3)-1))
      return Sh

# Dissolution rates

def F_lam_function(c,d,Sh):
      if c<c_sw: # [mol.cm⁻².s⁻¹]
            F=chemistry_properties.k_1/(1+chemistry_properties.k_1*d/(6*chemistry_properties.D_lam*chemistry_properties.c_eq)) 
      else:
            F_D=Sh*chemistry_properties.D_lam/d*(chemistry_properties.c_eq-c)
            F_S=k_n*(1-c/chemistry_properties.c_eq)**chemistry_properties.order_n
            F=min(F_D,F_S)
      return F

def F_turb_function(c,d,Sh):
      epsi_BDL=d/Sh
      if c<c_sw:
            F_D=Sh*chemistry_properties.D_lam/epsi_BDL*(chemistry_properties.c_eq-c)
            F_S=chemistry_properties.k_1*(1-c/chemistry_properties.c_eq)
            F=min(F_D,F_S)
      else:
            F_D=chemistry_properties.D_lam*(chemistry_properties.c_eq-c)/epsi_BDL
            F_S=k_n*(1-c/chemistry_properties.c_eq)**chemistry_properties.order_n
            F=min(F_D,F_S)
      return F

def concentration_diff_function(F,d,dl,Q):
      delta_c=F*math.pi*d/Q*dl
      return delta_c

def tube_increase_diameter_function(F,Q,delta_c,delta_t,d):
      def deltad_function(delta_d):
            return F*d*delta_t*4/chemistry_properties.rho_Ca-(d+delta_d)**2
      res = minimize(deltad_function,x0=1)
      delta_d=res.x[0]
      return delta_d


# %%
