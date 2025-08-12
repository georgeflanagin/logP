#!/usr/bin/env python
# coding: utf-8

# In[1]:


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn import datasets, linear_model
#from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeRegressor

from sklearn.utils import shuffle
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.feature_selection import SelectFromModel
from sklearn.metrics import accuracy_score

import itertools
from matplotlib.ticker import NullFormatter
import matplotlib.ticker as ticker
from sklearn import preprocessing
#get_ipython().run_line_magic('matplotlib', 'inline')

from rdkit import Chem
from rdkit.Chem import AllChem
#from rdkit.Chem.Draw import IPythonConsole
#from rdkit.Chem.Draw.MolDrawing import MolDrawing, DrawingOptions
from rdkit.Chem import PyMol
import re, glob
import os
import math
#import cirpy

###
# added functions from HPCLIB
###

def all_files_in(s:str, include_hidden:bool=False) -> str:
    """
    A generator to cough up the full file names for every
    file in a directory.
    """
    s = expandall(s)
    for c, d, files in os.walk(s):
        for f in files:
            s = os.path.join(c, f)
            if not include_hidden and is_hidden(s): continue
            yield s


def all_files_like(d:str, partial_name:str) -> str:
    """
    A list of all files that match the argument
    """
    yield from ( f for f in all_files_in(d) if partial_name in f )



def expandall(s:str) -> str:
    """
    Expand all the user vars into an absolute path name. If the
    argument happens to be None, it is OK.
    """
    return ( s if s is None
        else os.path.realpath(os.path.abspath(os.path.expandvars(os.path.expanduser(s))))



# In[2]:


#count_files = 0

def getFiles():
    filenames = [] # empty list for running list of files
    mols = [] # empy list for running list of molecules
    for file in glob.glob('*.out'): # get every .out file in current working directory
        files = file
        #find a finish file in the folder
        with open (file, 'r',errors='ignore') as file:
            string = file.read() #read the file into a string
            rgx_goodfile=(r'Thank you very much for using Q-Chem.')# find this pattern at the end of the sentences
            rgx_goodfile_min=(r'Successfully converged to a minimum')# find this pattern at the end of the sentences to reach the minimum
            good_file = re.search(rgx_goodfile,string)
            good_file2 = re.search(rgx_goodfile_min,string)
            # print (good_file2) #Thando
        #match = re.search(r'word:\w\w\w', str)
            if good_file:
            #    print ('found+good file is',good_file )
                #count_files += 1


                filenames.append(files) # add file name to list
                #print('file= ', file)
                #print ('filenames= ',filenames)
                mol = files[:9]#File names contain 4 digit ID
          #      print('mol=', mol)
                mols.append(mol)
           #     print('mols=', mols)
        file_df = pd.DataFrame([], columns =['Molecule', 'Gas', 'Water', 'Octanol'])

        mols = list(set(mols)) #remove duplicates
    #print('mols=', mols)
   # mols.type()
        file_df['Molecule'] = mols
        file_df=file_df.set_index('Molecule')
    #print ('file_df= ', file_df)


    #define regex pattern
   # rx_file = re.compile(r'''(?P<mol>\d{4}\D{3}.)-(?P<solvent>.*?)-(?P<func>.*?)-d-(?P<basis>.*?)[-(?P<solvM>.*?)]?.out''')

    for file in filenames:
        # search file for regex pattern
        #file_res = rx_file.search(file)re.split('-|\.|Conf|\*|\n',a)
        file_res = re.split('-|\.|Conf|\*|\n',file)
        #print('file_res= ', file_res)
        #print("file = ", file)   #Thando
        #save info found in regex search to variables

        conf = file_res[1]
        mol = file_res[0]+'conf'+conf


 #       print ('mol= ',mol)
        solvent = file_res[2]
        #print ('mol= ',mol)

       # print('solvent= ',solvent)
        #print('conf= ',conf)
        #determine where file goes
        if solvent == 'gas':
            file_df.at[mol, 'Gas'] = file

        if solvent == 'water':
            file_df.at[mol, 'Water'] = file

        if solvent == '1octanol':
            file_df.at[mol, 'Octanol'] = file


    return filenames, mols, file_df


# In[3]:


os.chdir('/home/kr7dh/Project-LogP/LogP-3/AllOutFiles')
#file_df.to_csv('df_test-data-sample.csv')

filenames, mol_list, file_df= getFiles()
#print('There are', len(mol_list), 'molecules and', len(filenames), 'output files to process.')
#file_df


# In[4]:


def getFileInfo(filename):
    with open (filename, 'r',errors='ignore') as file:
        string = file.read() #read the file into a string
        last_opt = string.rsplit(' Displacement from previous Coordinates is', 1) #split at text, only once.
        final_string = last_opt[1] #grab second entry from split, is the last opt cycle

    return final_string


# In[5]:





# In[35]:


file_df = file_df.dropna(axis = 0, how = 'all')


# In[7]:


g_feat = [ #list of features we will pull from gas phase Q-chem .out file
'G-TotE', # total energy
'G-Nuc-Rep', # nuclear repulsion
'G-HOMO', # HOMO energy
'G-LUMO', # LUMO energy
'G-dipX', # X component of dipole vector
'G-dipY', # Y component of dipole vector
'G-dipZ', # Z component of dipole vector
'G-dipTot', # Magnitude of dipole vector

]

w_feat = [
    'W-TotE', # total energy
    'W-Nuc-Rep', # nuclear repulsion
    'W-HOMO', # HOMO energy
    'W-LUMO', # LUMO energy
    'W-dipX', # X component of dipole vector
    'W-dipY', # Y component of dipole vector
    'W-dipZ', # Z component of dipole vector
    'W-dipTot', # Magnitude of dipole vector
    'W-SM8-0', # gas-phase elect-nuc energy
    'W-SM8-1', # liquid elect-nuc energy
    'W-SM8-2', # polarization free energy of solvation
    'W-SM8-3', # elect-nuc-pol free energy of system
    'W-SM8-4', # cavity-dispersion-solvent structure free energy
    'W-SM8-5', # (2) + (4)
    'W-SM8-6', # G-S(liq) free energy of system
    'W-SM8-7', #(1 - 0)
    'W-SM8-8',
    'W-SM8-9'
]

o_feat = [
    'O-TotE', # total energy
    'O-Nuc-Rep', # nuclear repulsion
    'O-HOMO', # HOMO energy
    'O-LUMO', # LUMO energy
    'O-dipX', # X component of dipole vector
    'O-dipY', # Y component of dipole vector
    'O-dipZ', # Z component of dipole vector
    'O-dipTot', # Magnitude of dipole vector
    'O-SM8-0', # gas-phase elect-nuc energy
    'O-SM8-1', # liquid elect-nuc energy
    'O-SM8-2', # polarization free energy of solvation
    'O-SM8-3', # elect-nuc-pol free energy of system
    'O-SM8-4', # cavity-dispersion-solvent structure free energy
    'O-SM8-5', # (2) + (4)
    'O-SM8-6', # G-S(liq) free energy of system
    'O-SM8-7', #(1 - 0)
    'O-SM8-8',
    'O-SM8-9'
]
colnames = g_feat + w_feat + o_feat
#print('We will have', len(colnames), 'molecular features in our dataframe') #Thando


# In[8]:


def get_gas_data(string): #
    #Get Final Energy

    rx_Etot = re.compile(r"""^\s*Final\s*energy\s*is\s*(?P<final_E>-?\d+\.\d+)""",re.MULTILINE | re.VERBOSE)
    Etot_res = rx_Etot.search(string)
    Etot_res = rx_Etot.search(string)
    if Etot_res == None: #Calculation likely failed and has no info.
        gas_data = np.empty(len(g_feat))
        gas_data[:] = np.nan
    else: #calculation likely worked and will have all info below
        Etot = float(Etot_res.group('final_E'))
       # print('Final Energy: ', Etot)

        #Get Nuclear Repulsion
        rx_nuc = re.compile(r'Nuclear Repulsion Energy =\s*(?P<Nuc>\d*?\.\d{3,})', re.MULTILINE)
        nuc_res = rx_nuc.search(string)
        repulsion = float(nuc_res.group('Nuc'))
       # print('Repulsion: ', repulsion)


        #Get Dipole data
        rx_dip = re.compile(r'''Dipole\sMoment\s.Debye.$
    .*\sX\s*?(?P<dipX>.\d+.\d+)\s*\sY\s*?(?P<dipY>.\d+.\d+)\s*\sZ\s*?(?P<dipZ>.\d+.\d+)
    \s*?Tot\s*(?P<dipTot>.\d+.\d+)''', re.MULTILINE)

        dip_res = rx_dip.search(string)
        #print("dip_res = ", dip_res)
        dipX = float(dip_res.group('dipX'))
        dipY = float(dip_res.group('dipY'))
        dipZ = float(dip_res.group('dipX'))
        dipTot = float(dip_res.group('dipTot'))
        #print('Total Dipole Moment: ', dipTot)

        #Get HOMO and LUMO
        rx_orb_LUMO = re.compile(r'''.*?Virtual.*$\s*?(?P<LUMO>-?\d.\d{4})''',re.MULTILINE)
        rx_orb_HOMO = re.compile(r'''(?P<HOMO>-\d.-?\d*\n.*)-- Virtual --$\s*?$''',re.MULTILINE)
        #rx_orb_HOMO = re.compile(r'''(?P<HOMO>-?\d.\d{4}$)-- Virtual --$\s*?$''',re.MULTILINE)

        orb_res_LUMO = rx_orb_LUMO.search(string)
        orb_res_HOMO = rx_orb_HOMO.search(string)

        homo = float(orb_res_HOMO.group('HOMO'))
        lumo = float(orb_res_LUMO.group('LUMO'))

        #print('HOMO: ', homo)
        #print('LUMO: ', lumo)
#-?\d*.\d*\n.*-- Virtual --$


        #gas_data = [Etot, repulsion, homo, lumo, dipX, dipY, dipZ, dipTot, pol_is, pol_an, pol_trace]
        gas_data = [Etot, repulsion, homo, lumo, dipX, dipY, dipZ, dipTot]

    return gas_data


# In[ ]:





# In[9]:


def get_solv_data(string):
    #Get Final Energy
    rx_Etot = re.compile(r"""^\s*Final\s*energy\s*is\s*(?P<final_E>-?\d+\.\d+)""",re.MULTILINE | re.VERBOSE)
    Etot_res = rx_Etot.search(string)

    if Etot_res == None: #Calculation likely failed and has no info.
        all_data = np.empty(len(w_feat))
        all_data[:] = np.nan
    else: #calculation likely worked and will have all info below
        Etot = float(Etot_res.group('final_E'))
       # print('Final Energy: ', Etot)

        #Get Nuclear Repulsion
        rx_nuc = re.compile(r'Nuclear Repulsion Energy =\s*(?P<Nuc>\d*?\.\d{3,})', re.MULTILINE)
        nuc_res = rx_nuc.search(string)
        repulsion = float(nuc_res.group('Nuc'))
        #print('Repulsion: ', repulsion)



        #Get HOMO and LUMO
        rx_orb_LUMO = re.compile(r'''.*?Virtual.*$\s*?(?P<LUMO>-?\d.\d{4})''',re.MULTILINE)
        rx_orb_HOMO = re.compile(r'''(?P<HOMO>-\d.-?\d*\n.*)-- Virtual --$\s*?$''',re.MULTILINE)
        #rx_orb_HOMO = re.compile(r'''(?P<HOMO>-?\d.\d{4}$)-- Virtual --$\s*?$''',re.MULTILINE)

        orb_res_LUMO = rx_orb_LUMO.search(string)
        orb_res_HOMO = rx_orb_HOMO.search(string)

        homo = float(orb_res_HOMO.group('HOMO'))
        lumo = float(orb_res_LUMO.group('LUMO'))
       # print('HOMO: ', homo)
       # print('LUMO: ', lumo)

        #Get Dipole data
        rx_dip = re.compile(r'''Dipole\sMoment\s.Debye.$
    .*\sX\s*?(?P<dipX>.\d+.\d+)\s*\sY\s*?(?P<dipY>.\d+.\d+)\s*\sZ\s*?(?P<dipZ>.\d+.\d+)
    \s*?Tot\s*(?P<dipTot>.\d+.\d+)''', re.MULTILINE)
        dip_res = rx_dip.search(string)
        dipX = float(dip_res.group('dipX'))
        dipY = float(dip_res.group('dipY'))
        dipZ = float(dip_res.group('dipX'))
        dipTot = float(dip_res.group('dipTot'))
    #     print('Total Dipole Moment: ', dipTot)



        #Get SM8 solvation data
        rx_smx = re.compile(r'''\(\d\).*?[\s\S]*?(?P<smN>-?\d*?\.\d{4,}).+?$''', re.MULTILINE)
        smx_res = rx_smx.finditer(string)
        smx_data = []
        for matchNum, match in enumerate(smx_res, start =1):
            smN = float(match.group('smN'))
            smx_data.append(smN)

        gas_data = [Etot, repulsion, homo, lumo, dipX, dipY, dipZ, dipTot]
        all_data = gas_data + smx_data
       # print(all_data)

    return all_data


#
# def harvest(gasFile):
#     print('Extracting data...')
#     #Get the gas data
#     if type(gasFile) == str: #if we have the file it will be a str.  NaN if not.
#         gasText = getFileInfo(gasFile)
#         gasData = get_gas_data(gasText) # This is a list with the data
#       #  print(gasData)
#     else:
#         #Fill the missing data with NaN
#         gasData = np.empty(len(g_feat))
#         gasData[:] = np.nan
#
#     gasDict = dict(zip(g_feat, gasData)) # make the dict
#
#
#
#     #combine dictionaries into one
#     final_dict = {**gasDict}
#    # print('final_dict',final_dict)
#     print('Done.')
#     return final_dict
#
#
#
#
#

# master_df = pd.DataFrame([], columns =  g_feat )
# master_df
# count = 0
# for index, row in file_df.iterrows():
#     count += 1
#    # print("index=", index)
#     gasFile = row['Gas']
#    # print(gasFile)
#
#     print(count, '/', len(mol_list), 'molecules completed.')
#     print()
#     #
#     mol_dict = harvest(gasFile)
#     #print(" mol_dict= ", mol_dict)
#     master_df.loc[index] = mol_dict
#
#
# master_df.to_csv('lipo-qc-data-sample.csv')
# master_df

# In[10]:



def harvest(gasFile, waterFile, octFile):
   # print('Extracting data...') #Thando
    #Get the gas data
    if type(gasFile) == str: #if we have the file it will be a str.  NaN if not.
        gasText = getFileInfo(gasFile)
        gasData = get_gas_data(gasText) # This is a list with the data
      #  print(gasData)
    else:
        #Fill the missing data with NaN
        gasData = np.empty(len(g_feat))
        gasData[:] = np.nan

    gasDict = dict(zip(g_feat, gasData)) # make the dict

#get the water data
    if type(waterFile) == str:
        waterText = getFileInfo(waterFile)
        waterData = get_solv_data(waterText)
    else:
        waterData = np.empty(len(w_feat))
        waterData[:] = np.nan

    waterDict = dict(zip(w_feat, waterData))

    #get the octanol data
    if type(octFile) == str:
        octText = getFileInfo(octFile)
        octData = get_solv_data(octText)
    else:
        octData = np.empty(len(o_feat))
        octData[:] = np.nan

    octDict = dict(zip(o_feat, octData))

    #combine dictionaries into one
    final_dict = {**gasDict, **waterDict, **octDict}
    #print('final_dict',final_dict)
    # print('Done.') #Thando
    return final_dict


# In[11]:


#final_dict


# for index, row in file_df.iterrows():
#     count += 1
#     print("****index****=", index)
#     print("row = ", row)

# In[34]:


master_df = pd.DataFrame([], columns =  g_feat + w_feat + o_feat)
#print("master_df= ", master_df)
count = 0
for index, row in file_df.iterrows():
    count += 1
    #print("****index****=", index)
    #print("row = ", row)
    gasFile = row['Gas']
    #print("gasFile = ", gasFile)
    waterFile = row['Water']
    #print("waterFile = ", waterFile)
    octFile = row['Octanol']
    #print("octFile= ", octFile )

    #
    mol_dict = harvest(gasFile,waterFile,octFile)
    #print(" mol_dict= ", mol_dict)

   # master_df.append(pd.Series(mol_dict, index=master_df.columns[:len(mol_dict)]), ignore_index=True)
    master_df.loc[index] = mol_dict
    # print(count, '/', len(mol_list), 'molecules completed.') #Thando
    # print() #Thando


master_df.to_csv('lipo-qc-data-sample.csv')
#master_df


# In[13]:


qc = master_df

qc['Molecule']= qc.index #create a new column mimicing index
qc = qc.astype({"Molecule": str}) #make it a string

qc['Molecule'] = qc['Molecule'].str.zfill(4) #pad with zeros
#qc=qc.set_index('Molecule') #replace with new str index

# print('Shape before drop:',qc.shape)
#qc = qc.dropna()
#print(qc['Molecule'])

#Calculated HOMO-LUMO gap (Gap = LUMO-HOMO)
qc['G-Gap'] =  qc['G-LUMO']- qc['G-HOMO']
qc['W-Gap'] =  qc['W-LUMO']- qc['W-HOMO']
qc['O-Gap'] =  qc['O-LUMO']- qc['O-HOMO']
#qc


# In[14]:


mol_id = []
conf_id = []
str1 = ("\n".join(map(str, qc['Molecule'])))
#print(str1)
#mols.apply(', '.join)
#print (type(str1))

#for line in str1:
#mol_res = re.split(r"""(?P<mol>\d{4}.)(?P<conf>\D{4}.)(?P<conf_id>\d{1}.)\n""",str1)
#mol_res = [re.findall(r'(?P<mol_id>\d+)(?P<conf>\w+?)(?P<conf_id>\d+)',str1) ]

regex = re.compile(r"(?P<mol_id>\d+)(?P<conf>\w+?)(?P<conf_id>\d+)")
mol_res = regex.finditer(str1)

#print('mol_res',mol_res)
#type(mol_res)


for match in mol_res:
    mol_idd = match.group('mol_id')
    mol_id.append(mol_idd)
    conf_idd = match.group('conf_id')
    conf_id.append(conf_idd)
   # print(mol_id)
    #print(conf_id)

#print('mol_id= ', mol_id)
#print('conf_id= ', conf_id)
#type(mol_id)
#mol_res = [re.findall(r'(?P<mol_id>\d+)(?P<conf>\w+?)(?P<conf_id>\d+)',str1,re.MULTILINE) ]




# In[32]:



se_mol = pd.Series(mol_id)
qc['Mol_ID'] = se_mol.values
se_conf = pd.Series(conf_id)
qc['Conf'] = 'Conf'+ se_conf.values
#qc=qc.set_index('Molecule')
#qc


# In[23]:



lipo_data = pd.read_csv("random_subset_tot_dataset_July29_remove7mol_with heavyatom_above_50.csv")


# In[ ]:





# In[25]:


#lipo = lipo_data[['ID', 'smiles', 'logP']]
lipo_data['ID'] = lipo_data['ID'].astype(str)
lipo = lipo_data[['ID', 'smiles', 'exp']]
#change to string
#lipo['ID'] = lipo['ID'].astype(str)

#pad ID column with zeros to 4 char.
#lipo['ID'] = lipo['ID'].str.zfill(4) #pad ID column with zeros to 4 char.

#Rename columns`

lipo = lipo.rename(index = float, columns={'ID':'Mol_ID'})
lipo = lipo.rename(index = float, columns={'exp':'logP'})

#set the index
#lipo =lipo.set_index('Mol_ID')

#drop rows missing data
#lipo = lipo.dropna()
#lipo


# In[29]:


all_df = qc.merge(lipo, on='Mol_ID', how='left')
#all_df


# In[31]:


all_df.to_csv('../set1_water_oct-output_data_ccsd_3conf_July15_2025.csv')


# count = 0
# for index, row in file_df.iterrows():
#     count += 1
#     gasFile = row['Gas']
#    # print(gasFile)
#     print('Done.')
#
#
#    # mol_dict = harvest(gasFile,waterFile,octFile)
#     #master_df.loc[index] = mol_dict
#     print(count, '/', len(mol_list), 'molecules completed.')
#
# # In[10]:

# In[ ]:

gasFile


# if type(gasFile) == str:
#     gasText = getFileInfo(gasFile) #if we have the file it will be a str.  NaN if not.
#     gasData = get_gas_data(gasText) # This is a list with the data
# else:
#     gasData = np.empty(len(g_feat))
#         #Fill the missing data with NaN
#
#     gasData[:] = np.nan
#
# gasDict = dict(zip(g_feat, gasData)) # make the dict

# gasDict

# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:




