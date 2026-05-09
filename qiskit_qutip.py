import qucat
from qucat import Network,GUI,L,J,C,R,G
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
import qutip

import qiskit_metal as metal
from qiskit_metal import designs
from qiskit_metal import MetalGUI, Dict
# import pyEPR as epr
import math
# from qiskit_metal.qlibrary.qubits.transmon_cross_fl import TransmonCrossFL
# from qiskit_metal.qlibrary.couplers.tunable_coupler_01 import TunableCoupler01
# from qiskit_metal.qlibrary.couplers.tunable_coupler_02 import TunableCoupler02
from qiskit_metal.qlibrary.user_components.my_qcomponent import *
from qiskit_metal.qlibrary.couplers.tunable_coupler_01 import TunableCoupler01
from qiskit_metal.qlibrary.terminations.open_to_ground import OpenToGround
from qiskit_metal.qlibrary.tlines.pathfinder import RoutePathfinder
from qiskit_metal.analyses.quantization.lumped_capacitive import load_q3d_capacitance_matrix
from qiskit_metal.analyses.quantization.lom_core_analysis import CompositeSystem, Cell, Subsystem, QuantumSystemRegistry
from scqubits import HilbertSpace,ParameterSweep
from scipy.constants import speed_of_light as c_light
from IPython.display import display
import pandas as pd


import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style='whitegrid')
phi0 = 2.067834e-15
h = 6.62607015e-34
e0 = 1.602176634e-19
Delta0 = 182e-6
# ==========================================
# calculate basic
# ==========================================
def get_g_qubit_resonator(f01, res_freq, Cg, C_q, C_r):
    ''' simple sank expression '''
    return np.sqrt(f01*res_freq)/2*Cg/np.sqrt(C_q*C_r)
def get_readout_purcelllimit(g, detuning, kappa):
    ''' 1/(2*pi*kappa * (g/detuning)^2)
    kappa is in Hz
    '''
    return 1/(2*np.pi*kappa*(g/detuning)**2)
def get_readout_purcell_coupling(kr,kf,dfr):
    '''
    '''
    return np.sqrt(kr*kf*(1+(2*dfr/kf)**2)/4)
def get_readout_purcelllimit_filter(g, drq,dfq, kf,J):
    ''' 
    '''
    return 1/(2*np.pi*4*J**2*kf*g**2/(kf**2+4*dfq**2)/(drq**2))
def get_criticalphotonnumber(g, detuning):
    '''
    https://arxiv.org/pdf/0810.1336.pdf
    '''
    return (detuning/(2*g))**2
def get_ZZshift_coupledqubit(g1, g2, c12_f01, q1_f01, q2_f01, q1_anh, q2_anh,gqq=0):
    '''
    '''
    d1 = q2_f01 - (q1_f01 + q1_anh)
    d2 = q1_f01 - (q2_f01 + q2_anh)
    DL = q1_f01 - c12_f01
    DR = q2_f01 - c12_f01
    # print(f"d1: {d1/1e6} MHz, d2: {d2/1e6} MHz, DL: {DL/1e6} MHz, DR: {DR/1e6} MHz")
    zeta = 1/(d1*DL**2) + 1/(d2*DR**2) + 1/(DL*DR**2) + 1/(DR*DL**2)
    return  2 * g1**2 * g2**2 * zeta + gqq

def get_Jstatic_coupledqubit(g1, g2, c12_f01, q1_f01, q2_f01, q1_anh, q2_anh,gqq=0):
    '''
    '''
    d1 = q2_f01 - (c12_f01)
    d2 = q1_f01 - (c12_f01)
    s1 = q1_f01 + c12_f01
    s2 = q2_f01 + c12_f01
    zeta = (1/d1+1/d2-1/s1-1/s2)
    return  g1 * g2 * 1/2  * zeta+ gqq
def get_Ec(C):
    '''Ec in Hz, assuming C is in Farad'''
    return ((e0)**2/(2*C))/h

def get_Cq(Ec):
    '''Ec in Hz, assuming C is in Farad'''
    return ((e0)**2/(2*Ec))/h

def get_Ej(freq, Ec):
    '''Ej in Hz, freq in Hz, Ec in Hz'''
    return (freq + Ec)**2/(8*Ec)

def get_Ic(Ej):
    '''Ej in Hz, Ic in Ampere'''
    return Ej*h*2*np.pi/(phi0)

def get_Lj(Ic):
    '''Ic in Ampere, Lj in Henry'''
    return phi0/(2*np.pi*Ic)

def get_R(Ic):
    return np.pi*Delta0/(2*Ic)

def get_drive_purcelllimit(Cq, fq, Cg, Re):
    '''
    Sank2014, p221, eq. F17
    Qc = (C_qubit/C_coupling)^2*Z0/Re
    where Z0 is the characteristic impedance of the qubit
    Re is the environment it is radiating into, now assuming 50 Ohm
    Express Z0 = sqrt(L/C) in term of the qubit frequency f_q = 1/(2*pi*sqrt(L*C))
    Z0 = 1/(2*pi*f_q*C_qubit)
    So Qc = C_qubit/(C_coupling)^2*1/(2*pi*f_q*Re)
    kappa is then f_q/Qc
    and the decay time is 1/(2*pi*kappa)
    '''
    return Cq / (Re * (2*np.pi*fq*Cg)**2)


import numpy as np
from scipy.optimize import linear_sum_assignment
# ==========================================
# for sweeping,  track the energy levels ,threshold is the top level
# ==========================================
def track_energy_levels(data_steps, threshold=10.0):
    """
    Tracks energy levels across simulation steps using the Hungarian Algorithm
    to minimize the Euclidean distance between energy values.
    """
    # Initialize tracking with the first step (filtered by threshold)
    current_energies = data_steps[0][data_steps[0] < threshold]
    num_states = len(current_energies)
    
    # history will store the evolution of each state label
    history = {i: [current_energies[i]] for i in range(num_states)}

    for s in range(1, len(data_steps)):
        next_energies = data_steps[s][data_steps[s] < threshold]
        
        # Create a cost matrix where Cost[i, j] is the distance between 
        # State i at time t and State j at time t+1
        # Cost_ij = |E_i(t) - E_j(t+1)|
        cost_matrix = np.abs(current_energies[:, np.newaxis] - next_energies)
        
        # Solve the Assignment Problem (Hungarian Algorithm)
        row_ind, col_ind = linear_sum_assignment(cost_matrix)
        
        # Update history based on the optimal assignment
        for r, c in zip(row_ind, col_ind):
            history[r].append(next_energies[c])
            
        # Update current reference for the next iteration
        current_energies = next_energies[col_ind]

    return history


class setfig():
    '''
       在绘图前对字体类型、字体大小、分辨率、线宽、输出格式进行设置.
       para colume = 1.半栏图片 7*6cm
                     2.双栏长图 14*6cm
       x轴刻度默认为整数
       手动保存时，默认输出格式为 pdf
       案例 Sample.1:
            fig=setfig(column=2)
            plt.semilogy(x, color='blue', linestyle='solid', label='信号1')
            plt.legend(loc='upper left')
            plt.xlabel('时间/t')
            plt.ylabel('幅度')
            plt.title('冲击声信号')
            fig.show()
    '''
    def __init__(self,column):
 
        self.column = column # 设置栏数
        # 对尺寸和 dpi参数进行调整
        plt.rcParams['figure.dpi'] = 300
 
        # 字体调整
        plt.rcParams['font.sans-serif'] = ['Arial'] 
        # 如果要显示中文字体,则在此处设为：simhei,Arial Unicode MS
        plt.rcParams['font.weight'] = 'light'
        plt.rcParams['axes.unicode_minus'] = False  # 坐标轴负号显示
        plt.rcParams['axes.titlesize'] = 8  # 标题字体大小
        plt.rcParams['axes.labelsize'] = 8  # 坐标轴标签字体大小
        plt.rcParams['xtick.labelsize'] = 8# x轴刻度字体大小
        plt.rcParams['ytick.labelsize'] = 8  # y轴刻度字体大小
        plt.rcParams['legend.fontsize'] = 8
 
        # 线条调整
        plt.rcParams['axes.linewidth'] = 1
 
        # 刻度在内，设置刻度字体大小
        plt.rcParams['xtick.direction'] = 'out'
        plt.rcParams['ytick.direction'] = 'out'
 
        # 设置输出格式为PDF
        plt.rcParams['savefig.format'] = 'pdf'
        plt.rcParams['figure.autolayout'] = True
 
    @property
    def tickfont(self):
        plt.tight_layout()
        ax1 = plt.gca()  # 获取当前图像的坐标轴
        # 更改坐标轴字体，避免出现指数为负的情况
        tick_font = matplotlib.font_manager.FontProperties(family='it', size= 8.0)
#         ax1.xaxis.set_major_locator
# #         for labelx  in ax1.get_xticklabels():
# #             labelx.set_fontproperties(tick_font)
# #         for labely in ax1.get_yticklabels():
# #             labely.set_fontproperties(tick_font)
#         ax1.xaxis.set_major_locator(ticker.MaxNLocator(integer=True))  # x轴刻度设置为整数
 
    @property
    def Global_font(self):
        # 设置基本字体
        plt.rcParams['font.sans-serif'] = ['Arial']  # 如果要显示中文字体,则在此处设为：simhei,Arial Unicode MS
        plt.rcParams['font.weight'] = 'light'
 
    def show(self):
        # 改变字体
        self.Global_font
        self.tickfont
        # 改变图像大小
        cm_to_inc = 1 / 2.54  # 厘米和英寸的转换 1inc = 2.54cm
        gcf = plt.gcf()  # 获取当前图像
        if self.column==1:
            gcf.set_size_inches(7 * cm_to_inc, 6 * cm_to_inc)
        elif self.column==0.5:
            gcf.set_size_inches( 7*0.4* cm_to_inc, 6*0.4 * cm_to_inc)
        else:
            gcf.set_size_inches(14 * cm_to_inc, 6 * cm_to_inc)



# ==========================================
# get your cap-matrix
# ==========================================
design_name_list = [
                        'test2_v6_20260505', # 0
                        ]
# 再往下钻到 itera
import os

# 或者
path = r''

num = 0
path_cm = path+ design_name_list[num]+'.csv'
# path_cm = r'G:\Data\GWG\2.1_100bits_coupler\100bit flip\100bit flip\g28\long_range_tunable_coupler_option28.csv'
ta_mat = pd.read_csv(path_cm, index_col=0)
ta_mat



import numpy as np
import matplotlib.pyplot as plt
from qucat import GUI
from scipy.constants import pi,hbar, h, e
# ==========================================
# Lj(phi)  A SQUID
# ==========================================
def Lj(phi):          # scipy里的tunabletransmon flux  ，第二种直接引入Lj（phi）
    # maximum Josephson energy
    Ecc = 0.1838e9
    coupler_freq = 4.5e9
    Ejmax = get_Ej(coupler_freq, Ecc)
    # junction asymmetry
    d = 0
    # flux to Josephson energy
    Ejc = Ejmax*np.cos(pi*phi) *np.sqrt(1+d**2 *np.tan(pi*phi)**2)
    # Josephson energy to inductance
    
    # C = Cc[0]
    # Ecc = ((e)**2/(2*C))/h
    # print(f"Ec = {Ec/1e9} GHz")
    
    
    f = (np.sqrt(8*Ejc*Ecc)-Ecc)
    # Josephson energy to inductance
    return (hbar/2/e)**2/(Ejc*h),f

phi_list = np.linspace(-0.5,0.5,100)
Lj_list,f_list = Lj(phi_list)
print(np.max(f_list))
plt.figure(figsize=(8,4))
plt.plot(phi_list, f_list/1e9)
plt.xlim(-0.5,0.5)
plt.ylim(0,10)
plt.xlabel('Flux (Phi/Phi0)')
plt.ylabel('Coupler Frequency (GHz)')
# plt.grid()
plt.tight_layout()
plt.show()


# ==========================================
# get H from qiskit-metal(transmon you can use the function above Lj(phi) to simulate a tunabletransmon)
# ==========================================
def calc_alpha():
    # ta_mat = cm
    qubit1_1='b1_p1'
    qubit1_2='b1_p2'
    qubit2_1='b2_p1'
    qubit2_2='b2_p2'
    coupler_1='c_to1'
    coupler_2='c_to2'
    ground='top_pad'
    # connector='connector_body_tunable_coupler1'
    opt1 = dict(
        node_rename = {ground: 'ground_main_plane'},
        cap_mat = ta_mat,
        ind_dict = {(qubit1_1, qubit1_2):5.58,
                    (qubit2_1, qubit2_2):10.1,
                    (coupler_1, coupler_2):10.9,},  # junction inductance in nH         #29   -0.006 , #18 500MHz 4, #17 400MHz 9
        jj_dict = {(qubit1_1, qubit1_2):'jj1',
                   (qubit2_1, qubit2_2):'jj2',
                   (coupler_1, coupler_2):'jjc'},
        cj_dict = {(qubit1_1, qubit1_2):0.0,
                   (qubit2_1, qubit2_2):0.0,
                   (coupler_1, coupler_2):0.0}, # junction capacitance in fF

    )
    cell_1 = Cell(opt1)

    # subsystem 1: transmon Alice
    q_opts = dict(
        # flux=1,
        # d = 0.5,
        ng=0,
        ncut = 10,
        truncated_dim = 4)
    transmon_alice = Subsystem(name='transmon_alice', sys_type='TRANSMON', nodes=['jj1'],q_opts=q_opts)

    # subsystem 2: transmon Bob
    q_opts_bob = dict(
        flux=0,
        d = 0,
        ng=0,
        ncut = 10,
        truncated_dim = 4)
    transmon_bob = Subsystem(name='transmon_bob', sys_type='TunableTRANSMON', nodes=['jjc'],q_opts=q_opts_bob)
    # subsystem 2: transmon Charlie
    transmon_charlie = Subsystem(name='transmon_charlie', sys_type='TRANSMON', nodes=['jj2'],q_opts=q_opts)


    composite_sys = CompositeSystem(
        subsystems=[transmon_alice, transmon_bob,transmon_charlie],
        cells=[cell_1],
        grd_node='ground_main_plane',
        # nodes_force_keep=['readout_alice']
    )

    cg = composite_sys.circuitGraph()
    hilbertspace = composite_sys.create_hilbertspace()
    #print(cg,hilbertspace)

    #hilbertspace = composite_sys.add_interaction()
    H=hilbertspace.hamiltonian()


    return cell_1, transmon_alice, transmon_bob, transmon_charlie, hilbertspace,H



# ==========================================
# get H from qiskit-metal(tunabletransmon) ,your cap-matrix form should have some rules 
# ==========================================
def calc_alpha_tunabletransmon(Ljc=10.9,Lj1=5.58,Lj2=10.1,flux=0):
    # ta_mat = cm
    qubit1_1='b1_p1'
    qubit1_2='b1_p2'
    qubit2_1='b2_p1'
    qubit2_2='b2_p2'
    coupler_1='c_to1'
    coupler_2='c_to2'
    ground='top_pad'
    # connector='connector_body_tunable_coupler1'
    opt1 = dict(
        node_rename = {ground: 'ground_main_plane'},
        cap_mat = ta_mat,
        ind_dict = {(qubit1_1, qubit1_2):Lj1,
                    (qubit2_1, qubit2_2):Lj2,
                    (coupler_1, coupler_2):Ljc,},  # junction inductance in nH         #29   -0.006 , #18 500MHz 4, #17 400MHz 9
        jj_dict = {(qubit1_1, qubit1_2):'jj1',
                   (qubit2_1, qubit2_2):'jj2',
                   (coupler_1, coupler_2):'jjc'},
        cj_dict = {(qubit1_1, qubit1_2):0.0,
                   (qubit2_1, qubit2_2):0.0,
                   (coupler_1, coupler_2):0.0}, # junction capacitance in fF

    )
    cell_1 = Cell(opt1)

    # subsystem 1: transmon Alice
    q_opts = dict(
        ng=0,
        ncut = 10,
        truncated_dim = 7)
    transmon_alice = Subsystem(name='transmon_alice', sys_type='TRANSMON', nodes=['jj1'],q_opts=q_opts)

    # subsystem 2: transmon Bob
    q_opts_bob = dict(
        flux=flux,
        d = 0,
        ng=0,
        ncut = 10,
        truncated_dim = 7)
    transmon_bob = Subsystem(name='transmon_bob', sys_type='TunableTRANSMON', nodes=['jjc'],q_opts=q_opts_bob)
    # subsystem 2: transmon Charlie
    transmon_charlie = Subsystem(name='transmon_charlie', sys_type='TRANSMON', nodes=['jj2'],q_opts=q_opts)


    composite_sys = CompositeSystem(
        subsystems=[transmon_bob,transmon_alice, transmon_charlie],
        cells=[cell_1],
        grd_node='ground_main_plane',
        # nodes_force_keep=['readout_alice']
    )

    cg = composite_sys.circuitGraph()
    hilbertspace = composite_sys.create_hilbertspace()
    #print(cg,hilbertspace)
    hilbertspace = composite_sys.add_interaction()
    H=hilbertspace.hamiltonian()
    return H


import numpy as np
import matplotlib.pyplot as plt
from qucat import GUI
from scipy.constants import pi,hbar, h, e

# ==========================================
# from Ec and idle qubits frequency get the L (H) 
# ==========================================

qubit_freqs = np.array([4.5e9, 4.7e9])
Ec = np.array([257.5e6, 258.2e6])
print(f"Qubit Ec: {Ec/1e6} MHz") 
Ej = get_Ej(qubit_freqs, Ec)
Ic = get_Ic(Ej)
l1,l2 = get_Lj(Ic)*np.array([0.994,0.994])
print(f"Qubit L: {l1*1e9} nH, {l2*1e9} nH ,{Lj(0.32)[0]*1e9}")        # notice ：*e9
#print(f"Qubit Ic: {l1*1e9} nA, {l2*1e9} nA")


# ==========================================
# its something for test low energy level
# ==========================================
H  = calc_alpha_tunabletransmon(Ljc=Lj(0)[0]*1e9,Lj1=l1*1e9,Lj2=l2*1e9,flux=0.32)
H.eigenstates()
ee, es = H.eigenstates()
ee = ee-ee[0]
egg = ee[2]             #q
geg = ee[3]             #q
gge = ee[1]             #c

ee_id = np.argmin(np.abs(ee- (egg+geg))) # eeg 110
print(ee_id)
eeg = ee[ee_id]
if ee_id == 9:
    fgg = ee[5]
    gfg = ee[8]
elif ee_id == 10:
    fgg = ee[7]
    gfg = ee[9]

print(f"q1 = {egg/1e3} GHz")
print(f"q1_a = {(fgg-2*egg)/1e3} GHz")
print(f"q2 = {geg/1e3} GHz")
print(f"q2_a = {(gfg-2*geg)/1e3} GHz")
print(f"q1q2 = {eeg/1e3} GHz")
zz = egg+geg-eeg
print(f'zz = {zz} MHz')
print(f"c = {gge/1e3} GHz")


# ==========================================
# 1. STATIC SWEEP & ENERGY EXTRACTION
# ==========================================
ee_sweep = []
phi_list = np.linspace(0.0, 0.4, 61)

for j in phi_list: 
    H  = calc_alpha_tunabletransmon(Ljc=Lj(0)[0]*1e9, Lj1=l1*1e9, Lj2=l2*1e9, flux=j)
    ee, es = H.eigenstates()
    ee = ee - ee[0]  # redefine
    ee_sweep.append(ee / 1e3) # 转换为 GHz
ee_sweep = np.array(ee_sweep)

threshold_val =10
tracked_history = track_energy_levels(ee_sweep, threshold=threshold_val)


# plt
plt.figure(figsize=(10, 6))
# 遍历每一个被追踪的状态（即 history 中的每一个键）
for state_id, energies in tracked_history.items():
    # 绘制该状态的能级随 phi 的变化
    # x轴是 phi_list，y轴是追踪到的能量值
    match state_id:
        case 0:
            label_name = '$|000\\rangle$'
        case 1:
            label_name = '$|001\\rangle$'
        case 2:
            label_name = '$|100\\rangle$'
        case 3:
            label_name = '$|010\\rangle$'
        case 4:
            label_name = '$|002\\rangle$'
        case 5:
            label_name = '$|101\\rangle$'
        case 6:
            label_name = '$|200\\rangle$'
        case 7:
            label_name = '$|011\\rangle$'
        case 8:
            label_name = '$|020\\rangle$'
        case 9:
            label_name = '$|110\\rangle$'                     
        case _:
            label_name = '$|undefine\\rangle$'

    plt.plot(phi_list, energies, label=label_name, alpha=0.7)

# a example to add two energy levels
list1 = tracked_history[2]
list2 = tracked_history[3] 
result = [x + y for x, y in zip(list1, list2)]
plt.plot(phi_list, result, label='$|010\\rangle$+$|100\\rangle$' , alpha=0.7)


plt.xlabel(r'Flux $\phi$ ($\Phi_0$)')
plt.ylabel('Energy (GHz)')
plt.title(f'Energy Levels vs Flux (Tracked up to {threshold_val} GHz)')
plt.legend()
plt.grid(True, alpha=0.3)
plt.show()


# 打印某个特定状态（例如基态或第一激发态）的数据
#if 0 in tracked_history:
#    print(f"State 0 (Ground State) energies: {tracked_history[0]}")


# ==========================================
# 2. STATE IDENTIFICATION (Detrended to Ground)
# ==========================================
f_001,f_100, f_010, f_110,f_200,f_020 = [], [], [],[],[],[]

for state_id, energies in tracked_history.items():
    # 绘制该状态的能级随 phi 的变化
    # x轴是 phi_list，y轴是追踪到的能量值
    match state_id:
        case 0:
            label_name = '$|000\\rangle$'
        case 1:
            label_name = '$|001\\rangle$'
            f_001 = energies
        case 2:
            label_name = '$|100\\rangle$'
            f_100 = energies
        case 3:
            label_name = '$|010\\rangle$'
            f_010 = energies
        case 4:
            label_name = '$|002\\rangle$'
        case 5:
            label_name = '$|101\\rangle$'
        case 6:
            label_name = '$|200\\rangle$'
            f_200 = energies
        case 7:
            label_name = '$|011\\rangle$'
        case 8:
            label_name = '$|020\\rangle$'
            f_020 = energies
        case 9:
            label_name = '$|110\\rangle$'
            f_110 = energies                     
        case _:
            label_name = '$|undefine\\rangle$'

f_001,f_100, f_010, f_110 = np.array(f_001),np.array(f_100), np.array(f_010), np.array(f_110)

Lj_list,f_list = Lj(phi_list)
f_list = f_list/(f_list[0]/f_001[0]) 

zeta_q1=f_100 - f_100[0]
zeta_q2 = f_010 - f_010[0]

zz_freq=f_110 - (f_100 + f_010)

gate_time_ns = np.pi / (2 * np.abs(zz_freq))

# Find the Amplitude for an 80ns gate
target_t = 80.0

# interpolate phase to find the point where it crosses -pi
from scipy.interpolate import interp1d
interp_func = interp1d(phi_list, gate_time_ns, kind='cubic') #cubic 
phi_fine = np.linspace(phi_list[0], phi_list[-1], 1000)
gate_fine = interp_func(phi_fine)
crossing_idx = np.argmin(np.abs(gate_fine - target_t))    #choose gatetime
phi_80 = phi_fine[crossing_idx]                           #choose phi
print(f"Estimated phi for 80ns gate: {phi_80:.4f}")
phi_index = np.argmin(np.abs(phi_list - phi_80))
print(f"ZZ at target: {zz_freq[phi_index]*1e3:.2f} MHz")

#for max leakage 
gcq1 = np.min(f_100-f_001)/2
print(f"gcq1 = {gcq1} GHz")
Dcq1 = f_list-f_100[0]
Jcq1 = gcq1**2/Dcq1                  #chi cq1
gcq2 = np.min(f_010-f_001)/2
print(f"gcq2 = {gcq2} GHz")
Dcq2 = f_list-f_010[0]
Jcq2 = gcq2**2/Dcq2                  #chi cq2

Leakcq1 = gcq1**2/(gcq1**2+(Dcq1/2)**2)
Leakcq2 = gcq2**2/(gcq2**2+(Dcq2/2)**2)
print(f"Leakage_cq1_max = {Leakcq1[phi_index]}")
print(f"Leakage_cq2_max = {Leakcq2[phi_index]}")

# plt.figure()

# plt.plot(phi_list ,Leakcq1, label='$Leakage_{cq1}$')
# plt.plot(phi_list ,Leakcq2, label='$Leakage_{cq2}$')
# plt.vlines(phi_80,0,1,colors='k',linestyles='--',label=f'{target_t}ns = {phi_80:.4f}')
# plt.legend()
# plt.show()

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 8), sharex=True)


# ax0.plot(phi_list ,Jcq1*1e3, label='$J_{cq1}$')

# ax0.plot(phi_list ,Jcq2*1e3, label='$J_{cq2}$')
# ax0.vlines(phi_80,0,100,colors='k',linestyles='--',label=f'{target_t}ns = {phi_80:.4f}')
# ax0.legend(loc='upper left')
# ax0.set_title("Effective Coupling Strengths")
# ax0.set_ylim(0,100)

# Top Plot: Frequency Shifts
ax1.plot(phi_list, zeta_q1 * 1e3, label='Q1 Single-Qubit Shift ($\zeta_1$)')
ax1.plot(phi_list, zeta_q2 * 1e3, label='Q2 Single-Qubit Shift ($\zeta_2$)')
ax1.plot(phi_list, zz_freq * 1e3, label='ZZ Interaction ($\\alpha_{ZZ}$)')
ax1.vlines(phi_80, np.min([zeta_q1,zeta_q2,zz_freq])*1e3, np.max([zeta_q1,zeta_q2,zz_freq])*1e3, colors='k', linestyles='--', label=f'{target_t}ns = {phi_80:.4f}')
ax1.set_ylabel('Frequency Shift (MHz)')
ax1.set_title("Frequency Shift")
ax1.legend(loc='upper right')

# Bottom Plot: Gate Time
ax2.plot(phi_list, gate_time_ns, lw=2)
ax2.hlines(target_t,np.min(phi_list), np.max(phi_list), colors='k',ls='--', label=f'Target {target_t}ns')
ax2.vlines(phi_80, 0,200, colors='k', ls='--', label=f'Amplitude: {phi_80:.4f}')
ax2.set_ylabel('CZ Gate Time (ns)')
ax2.set_xlabel('Flux ($\Phi$)')
ax2.set_ylim(0, 200)
ax2.legend(loc='upper right')

plt.tight_layout()
plt.show()


import numpy as np
import matplotlib.pyplot as plt
from qutip import Qobj

def get_real_H(phi):
    # Generates the physical Hamiltonian from QuCat (Assumes Circuit1/Lj defined)
    h_raw = calc_alpha_tunabletransmon(Ljc=Lj(0)[0]*1e9,Lj1=l1*1e9,Lj2=l2*1e9,flux=phi).full() / 1e3  # MHz -> GHz
    return Qobj(h_raw)

def find_idx(q1, q2, cp):
    alpha = -0.256
    # print(f"Finding idx for q1={q1}, q2={q2}, cp={cp}")
    freq =  (q1*f1 + alpha*np.clip(q1-1,0,None) + q2*f2 + alpha*np.clip(q2-1,0,None)+ cp*fc)
    print(f"Target frequency: {freq:.3f} GHz")
    return np.argmin(np.abs(ee_i - freq))

def get_cosh_pulse(t, t_start=10, plateau=30.0, width=10.0, eps=5.0):
    width = width/2
    w = eps / width
    A = np.cosh(eps / 2)
    t1 = t_start
    t2 = t_start + width
    t3 = t2 + plateau
    t4 = t3 + width
    # offset = 13.264578959327372
    # span = 14.264578959327372
    if t < t1 or t > t4:
        return 0
    # 1. Raising Edge (Starts at 0, ends at 1)
    elif t1 <= t < t2:
        return ((A - np.cosh(w * (t - t2))) / (A - 1) +3.255251930412764)/4.255251930412764
        # return ((A - np.cosh(w * (t - t2))) / (A - 1) + offset)/span
    # 2. Plateau (Stay at 1)
    elif t2 <= t < t3:
        return 1.0
    # 3. Falling Edge (Starts at 1, ends at 0)
    elif t3 <= t <= t4:
        return ((A - np.cosh(w * (t - t3))) / (A - 1) +3.255251930412764)/4.255251930412764
        # return ((A - np.cosh(w * (t - t3))) / (A - 1) + offset)/span
    return 0

def plot_data(data, tlist):
    data['11_phase'] = np.unwrap(data['11_phase'])
    data['10_phase'] = np.unwrap(data['10_phase'])
    data['01_phase'] = np.unwrap(data['01_phase'])
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8,8), sharex=True)

    # Population
    ax1.plot(tlist, 1-np.array(data['instant_110']), label='$1-P_{|110\\rangle}$')
    ax1.plot(tlist, data['100'], label='$P_{|100\\rangle}$', ls='--')
    ax1.plot(tlist, data['010'], label='$P_{|010\\rangle}$', ls='--')
    ax1.plot(tlist, data['200'], label='$P_{|200\\rangle}$', ls='--')
    ax1.plot(tlist, data['020'], label='$P_{|020\\rangle}$', ls='--')
    ax1.plot(tlist, data['001'], label='$P_{|001\\rangle}$', ls='--')

    ax1.set_ylabel('Population'), ax1.legend()
    ax1.set_yscale('log')
    ax1.set_title("CZ Population & Phase Evolution")

    # Phase
    ax2.hlines(y=-np.pi, xmin=tlist[0], xmax=tlist[-1], color='k', ls='--', label='Target $-\pi$')
    ax2.plot(tlist, data['10_phase'],  label='Q1 Phase $\phi_{10}$')
    ax2.plot(tlist, data['01_phase'],  label='Q2 Phase $\phi_{01}$')
    ax2.plot(tlist, data['11_phase'],  label='ZZ Phase $\phi_{11}$')
    ax2.plot(tlist, data['11_phase']-data['10_phase']-data['01_phase'], label='Conditional Phase $\phi_{11}-\phi_{10}-\phi_{01}$')
    ax2.set_ylabel('Phase (rad)'), ax2.set_xlabel('Time (ns)'), ax2.legend()

    plt.tight_layout()
    plt.show()

    print(f"Final True Population: {data['instant_110'][-1]:.6f}")
    print(f"Final Phase: {data['11_phase'][-1]-data['10_phase'][-1]-data['01_phase'][-1]:.4f} rad")

phi_idle = phi_list[np.argmin(np.abs(zz_freq))]
#phi_idle = 0.2738
print(f"Idle Flux: {phi_idle:.4f}")
t_gate = 80.0                 #门时长
t_total = t_gate+20
dt = 1
tlist = np.arange(0, t_total, dt)
pulse = np.array([get_cosh_pulse(t, t_start=10, plateau=0.0, width=t_gate, eps=1.0) for t in tlist])
plt.figure(figsize=(8,4))
plt.plot(tlist, pulse)
plt.title("Cosh Pulse Shape")
plt.xlabel("Time (ns)")
plt.ylabel("Normalized Amplitude")
plt.show()


data_list = []
fidelity_results = []
# phi_80
# for phi_id, phi_target in enumerate(np.linspace(-0.02, 0.02, 5)+0.02):
phi_idle=phi_idle
for phi_id, phi_target in enumerate(np.linspace(-0.002, 0.002, 5)+0.134):

    # 1. SETUP BASELINE
    H_idle_q = get_real_H(phi_idle)
    ee_i, es_i = H_idle_q.eigenstates()
    ee_i0=ee_i
    ee_i=ee_i-ee_i[0]
    f1, f2, fc = ee_i[2], ee_i[3], ee_i[1]    # -ee_i[0]???

    # Map indices
    idx_100, idx_010, idx_110 = find_idx(1,0,0), find_idx(0,1,0), find_idx(1,1,0)
    idx_200, idx_020, idx_001 = find_idx(2,0,0), find_idx(0,2,0), find_idx(0,0,1)
    ee_i=ee_i0
    # Use 110 frequency for frame subtraction
    E_frame_110 = float(ee_i[idx_110])
    
    # ---------------------------------------------------------
    # 2. THE MAIN LOGGING RUN (Starts with |110>)
    # ---------------------------------------------------------
    psi = es_i[idx_110]
    ref_110 = es_i[idx_110]          #check state[110]   
    data = {'static_110':[], 'instant_110':[], '100':[],'010':[],'200':[], 
            '020':[],'001':[],'11_phase':[], '10_phase':[], '01_phase':[], 'phi':[], 'pulse':[]}
    pulse = []

    for t in tlist:
        s_norm = get_cosh_pulse(t, t_start=10, plateau=0.0, width=t_gate, eps=1.0)
        current_phi = phi_idle + s_norm * (phi_target - phi_idle) #get current phi using phi_idle
        pulse.append(current_phi)
        #print(f'current_phi:{current_phi},phi_idle:{phi_idle},s_norm:{s_norm},phi_target:{phi_target}')
        H_lab = get_real_H(current_phi)
        #print(type(E_frame_110), E_frame_110.shape if hasattr(E_frame_110, 'shape') else 'no shape')
        # Shifted by 110 frame for your specific phase log
        H_shifted = (H_lab - E_frame_110 )* 2 * np.pi                  #shift
        print(E_frame_110)
        dU = (-1j * H_shifted * dt).expm()
        psi = dU * psi                                                 #state 110 evolution
        print(psi[idx_110][0])
        evals, evecs = H_shifted.eigenstates()
        overlaps = [abs(ev.overlap(ref_110))**2 for ev in evecs]  #sqrt find
        curr_110_idx = np.argmax(overlaps)        
        
        # 5. Log Data (Preserved exactly as requested)
        data['static_110'].append(abs(psi.overlap(ref_110))**2)
        data['instant_110'].append(abs(psi.overlap(evecs[curr_110_idx]))**2)
        #data['100'].append(abs(psi[idx_100][0,0])**2)
        #data['010'].append(abs(psi[idx_010][0,0])**2)
        #data['200'].append(abs(psi[idx_200][0,0])**2)
        #data['020'].append(abs(psi[idx_020][0,0])**2)
        #data['001'].append(abs(psi[idx_001][0,0])**2)
        data['100'].append(abs(psi[idx_100][0])**2)
        data['010'].append(abs(psi[idx_010][0])**2)
        data['200'].append(abs(psi[idx_200][0])**2)
        data['020'].append(abs(psi[idx_020][0])**2)
        data['001'].append(abs(psi[idx_001][0])**2)
        data['11_phase'].append(np.angle(psi.overlap(ref_110)))
        data['phi'].append(phi_target)
    data['pulse'].append(pulse)

    # ---------------------------------------------------------
    # 3. FIDELITY CALCULATION (Evolve 100 and 010)
    # ---------------------------------------------------------
    # We need the single-qubit phases to calculate the CZ fidelity
    phases_sq = []
    pops_sq = []
    name = ['10', '01']
    for i, start_idx in enumerate([idx_100, idx_010]):        #start
        psi_sq = es_i[start_idx]
        #E_frame_sq = ee_i[start_idx]
        E_frame_sq = float(ee_i[start_idx])
        for t in tlist:
            s_norm = get_cosh_pulse(t, t_start=10, plateau=0.0, width=t_gate, eps=1.0)
            curr_phi = phi_idle + s_norm * (phi_target - phi_idle)
            # Use same frame subtraction logic
            #H_eff_sq = (get_real_H(curr_phi) - E_frame_sq * np.eye(H_lab.shape[0]))* 2 * np.pi
            H_eff_sq = (get_real_H(curr_phi) - E_frame_sq )* 2 * np.pi
            psi_sq = (-1j * H_eff_sq * dt).expm() * psi_sq  
            data[f'{name[i]}_phase'].append(np.angle(psi_sq.overlap(es_i[start_idx])))
            
        phases_sq.append(np.angle(psi_sq.overlap(es_i[start_idx])))
        pops_sq.append(abs(psi_sq.overlap(es_i[start_idx]))**2)

    # Calculate Conditional Phase: Phi_11 - (Phi_10 + Phi_01)
    # (Assuming Phi_00 is 0 in this frame)
    phi_11 = data['11_phase'][-1]
    phi_10, phi_01 = phases_sq[0], phases_sq[1]
    alpha = phi_11 - phi_10 - phi_01 
    alpha = (alpha) % (2 * np.pi)  # Wrap to [0, 2*pi]

    # Calculate Average Gate Fidelity
    # This accounts for population loss (leakage) and phase error
    # We assume |00> has 1.0 pop and 0 phase.
    pop_11 = data['instant_110'][-1]
    pop_10, pop_01 = pops_sq[0], pops_sq[1]
    
    # Trace of U_ideal^dag * U_actual
    # For CZ, ideal phase is pi. 
    trace_u = 1 + np.sqrt(pop_10)*np.exp(1j*0) + np.sqrt(pop_01)*np.exp(1j*0) + \
              np.sqrt(pop_11)*np.exp(1j*(alpha - np.pi))
    
    d = 4          #2**n_bits
    fidelity = (abs(trace_u)**2 + d) / (d * (d + 1))
    
    data['cphase'] = alpha
    
    data_list.append(data)
    fidelity_results.append({'phi': phi_target, 'fid': fidelity, 'phase': alpha})
    print(f"Phi: {phi_target:.4f} | Fidelity: {fidelity:.5f} | Phase: {alpha:.3f} rad")


    sweep_phi = []
sweep_phase = []
sweep_population = []
for data in data_list:
    sweep_phi.append(data['phi'][-1])
    sweep_population.append((data['instant_110'][-1],data['static_110'][-1],data['100'][-1],data['010'][-1],data['200'][-1], data['020'][-1], data['001'][-1]))
    sweep_phase.append(data['cphase'])
sweep_phase = 2*np.pi-np.abs(np.unwrap(sweep_phase))
sweep_population = np.array(sweep_population)


fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(8,12), sharex=True)

# Population

ax1.plot(sweep_phi, 1-np.array(sweep_population[:,0]), 'o-',label='$1-P_{|110\\rangle}$')
ax1.plot(sweep_phi, sweep_population[:,4], 'o-',label='Q1 $P_{|200\\rangle}$',)
ax1.plot(sweep_phi, sweep_population[:,3], 'o-',label='Q2 $P_{|010\\rangle}$',)
ax1.plot(sweep_phi, sweep_population[:,2], 'o-',label='Q1 $P_{|100\\rangle}$',)
ax1.plot(sweep_phi, sweep_population[:,5], 'o-',label='Q2 $P_{|020\\rangle}$',)
ax1.plot(sweep_phi, sweep_population[:,6], 'o-',label='C $P_{|001\\rangle}$',)
ax1.set_ylim(1e-8,0.1), ax1.set_xscale('linear')

ax1.set_ylabel('Population'), ax1.legend(), 
ax1.set_yscale('log')
ax1.set_title("Population")
ax1.legend(loc='upper right')


# Phase
ax2.plot(sweep_phi, sweep_phase, 'bo-', alpha=0.5, label='Conditional Phase $\phi_{11}$')
ax2.axhline(y=np.pi, color='k', ls='--')
ax2.set_ylabel('Phase (rad)'), ax2.set_xlabel('Pulse Flux $\Phi$'), ax2.legend(),
ax2.set_title("Phase")

# interpolate phase to find the point where it crosses -pi
from scipy.interpolate import interp1d
interp_func = interp1d(sweep_phi, sweep_phase, kind='cubic')
phi_fine = np.linspace(sweep_phi[0], sweep_phi[-1], 1000)
phase_fine = interp_func(phi_fine)
crossing_idx = np.argmin(np.abs(phase_fine - np.pi))
phi_crossing = phi_fine[crossing_idx]
print(f"Estimated phi for -pi phase: {phi_crossing:.4f}")
ax2.plot(phi_fine, phase_fine, 'b--')
ax2.axvline(x=phi_crossing, color='k', ls='--', label=f'Estimated $\Phi$ for $\pi$: {phi_crossing:.4f}')
ax2.legend(loc='upper right')

t1 = np.array([30e-6, 30e-6])
t2 = np.array([15e-6, 15e-6])
tphi = 1/(1/t2-1/(2*t1))
d = 2**2
t = t_gate*1e-9
r_coh = d/(2*(d+1))*t*np.sum(1/t1+1/tphi)


phis = [r['phi'] for r in fidelity_results]
fids = np.array([r['fid'] for r in fidelity_results])
max_fid = np.max(fids)

from scipy.interpolate import interp1d
interp_func = interp1d(phis, fids, kind='cubic')
phi_fine = np.linspace(phis[0], phis[-1], 1000)
f_fine = interp_func(phi_fine)
phi_crossing_fid = phi_fine[np.argmax(np.abs(f_fine))]
max_data_id = int(np.argmax(np.abs(f_fine))*len(phis)/len(phi_fine))

print(f"Maximum Fidelity: {max_fid:.5f} at phi={phis[np.argmax(fids)]:.4f}")
ax3.plot(phis, fids, 'bo-', label=f'Ideal Fidelity = {max_fid:.5f}',alpha=0.5)
ax3.plot(phi_fine, f_fine, 'b--')

f_coh = fids*(1-r_coh)
max_f_coh = np.max(f_coh)
ax3.plot(phis, f_coh, 'ro-', label=f'With T1 = {np.mean(t1)*1e6:.1f}us, T2 = {np.mean(t2)*1e6:.1f}us \n{t_gate}ns Coherence Limit = {max_f_coh:.5f}',alpha=0.5)
ax3.axvline(x=phi_crossing_fid, color='k', ls='--', label=f'Optimal $\Phi$: {phi_crossing_fid:.4f}')
ax3.set_xlabel('Pulse Flux'), ax3.set_ylabel('Fidelity'), ax3.legend(loc='upper right')
ax3.set_ylim(0.1,1)
plt.tight_layout()
plt.show()


plot_data(data_list[max_data_id], tlist)