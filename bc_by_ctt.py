from joblib import dump, load
from scipy.optimize import curve_fit
from wrf import getvar, interplevel, latlon_coords, CoordPair, ll_to_xy, g_ctt
import cartopy.feature as cfeature
import os
import re
from scipy.stats import rankdata
from matplotlib.colors import LogNorm
from scipy.stats import skew, kurtosis
from scipy.stats import linregress
from matplotlib.colors import Normalize
from xgboost import XGBRegressor
from scipy.stats import kstest
from scipy.stats import norm
import numpy as np
from pyproj import Proj
from datetime import datetime, timedelta
import time
import netCDF4 as nc
import matplotlib.pyplot as plt
from netCDF4 import Dataset
import cartopy.crs as ccrs
from wrf import getvar, interplevel, latlon_coords, CoordPair, ll_to_xy
import seaborn as sns
from statsmodels.nonparametric.smoothers_lowess import lowess
from scipy.stats import rankdata

import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from mpl_toolkits.basemap import Basemap
from scipy.interpolate import griddata
import pandas as pd
from scipy.stats import gaussian_kde
from matplotlib.colors import ListedColormap, BoundaryNorm
from scipy.stats import uniform

import xarray as xr
import glob
import sys

from sklearn.model_selection import RandomizedSearchCV
from sklearn.linear_model import LinearRegression, RidgeCV
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.metrics import mean_absolute_error

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV
from sklearn.model_selection import cross_val_score
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report, roc_auc_score

from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error

from mpi4py import MPI

sdate_str = sys.argv[1]
exp_name = sys.argv[2]
thin= sys.argv[3]
bcout_dir = f"/data/bc_output/"

TEMP = 273.15
span = 0.05
corp =0.6 #correction percent

edate_str=sdate_str
sdate = datetime.strptime(sdate_str, "%Y%m%d%H")
edate = datetime.strptime(edate_str, "%Y%m%d%H")
psdate = sdate-timedelta(hours=1)
pedate = edate+timedelta(hours=1)
psdate_str = psdate.strftime("%Y%m%d%H")

ntime=0
cdate = sdate #current time!
dates = []
dates_str = []

while cdate <= edate:
	cdate_str = cdate.strftime("%Y%m%d%H")
	dates_str.append(cdate_str)
	dates.append(cdate)
	cdate += timedelta(hours=6)
	ntime += 1

yy = [s[0:4] for s in dates_str]
mm = [s[4:6] for s in dates_str]
dd = [s[6:8] for s in dates_str]
hh = [s[8:10] for s in dates_str]

#-----------------------------------------------------------------------
#.......................................................................

rc_dir = f"/data/bc_input/diag/"
instrument = "himawari-8-ahi"
filename = f"diags_{instrument}_*"
chan = 3

lat = []
lon = []
obs = []
bak = []
bakclr = []
inv = []
qc = []
isflg = []
err = []
#maxsize=9743

for f in glob.glob(rc_dir+filename):
	fname = os.path.basename(f)
	ts = fname.split("_")[-1].split(".")[0]
	dt = datetime.strptime(ts, "%Y%m%d%H")
	if sdate <= dt <= edate:
		with Dataset(f,"r") as infile:
			sizes = [Dataset(f)["lat"][:].size for f in glob.glob(rc_dir+filename)]
			maxsize = max(sizes)
			print(maxsize)
			tb_lat = infile["lat"][:]
			tb_lon = infile["lon"][:]
			ichan = infile["ichan"][:]
			tb_obs = infile["tb_obs"][:, chan]
			tb_bakclr = infile["tb_bak_clr"][:, chan]
			tb_bak = infile["tb_bak"][:, chan]
			tb_isflg = infile["isflg"][:].astype(float)
			tb_qc = infile["tb_qc"][:, chan].astype(float)
			print(f"channel is.. {ichan[chan]}")
		
			lat.append(np.pad(tb_lat, (0, maxsize-tb_lat.size), constant_values=np.nan))
			lon.append(np.pad(tb_lon, (0, maxsize-tb_lon.size), constant_values=np.nan))
			bak.append(np.pad(tb_bak, (0, maxsize-tb_bak.size), constant_values=np.nan))
			bakclr.append(np.pad(tb_bakclr, (0, maxsize-tb_bakclr.size), constant_values=np.nan))
			obs.append(np.pad(tb_obs, (0, maxsize-tb_obs.size), constant_values=np.nan))
			qc.append(np.pad(tb_qc, (0, maxsize-tb_qc.size), constant_values=np.nan))
			isflg.append(np.pad(tb_isflg, (0, maxsize-tb_isflg.size), constant_values=np.nan))


lat = np.array(lat)
lon = np.array(lon)
bak = np.array(bak)
bakclr = np.array(bakclr)
obs = np.array(obs)
qc = np.array(qc)
isflg = np.array(isflg)
omb = obs-bak

Co = abs(obs-bakclr)
Cm = abs(bak-bakclr)
Ca = (Co+Cm)/2

#-----------------------------------------------------------------------
wrf_dir = f"/data/wrf_output/"
wrf_files = "wrfvar_input_d01_*"
wrfctt = []

for f in glob.glob(wrf_dir+wrf_files):
	fname = os.path.basename(f)
	ts = fname.split("_")[-1].split(".")[0]
	dt = datetime.strptime(ts, "%Y%m%d%H")+timedelta(hours=1)
	
	if sdate == dt:
		with Dataset(f,"r") as infile:
			print(f)
			ctt = g_ctt.get_ctt(infile, fill_nocloud=True)+273.15
			lats, lons = latlon_coords(ctt)
			xy = ll_to_xy(infile, lat[0,:], lon[0,:])
			x= xy[0]
			y= xy[1]
			ctt_pixel = ctt.values[y,x]
			wrfctt.append(np.pad(ctt_pixel, (0, maxsize-ctt_pixel.size), constant_values=np.nan))

wrfctt = np.array(wrfctt)
#-----------------------------------------------------------------------

gk2a_dir = f"/data/GK-2A/"
gk2a_files = f"{yy[0]}/CTPS_EA_*.nc"
gk2actt = []

lcname = "gk2a_ami_ea020lc_latlon.nc"
lcfi = Dataset(gk2a_dir+lcname,"r")
lclat = lcfi.variables["lat"][:]
lclon = lcfi.variables["lon"][:]
lclat = lclat.ravel()
lclon = lclon.ravel()
points = np.column_stack((lclon, lclat))

for f in glob.glob(gk2a_dir+gk2a_files):
    fname = os.path.basename(f)
    ts = fname.split("_")[-1].split(".")[0]
    dt = datetime.strptime(ts, "%Y%m%d%H%M")

    for i in range(ntime):
        if dt == dates[i]:
            with Dataset(f,"r") as infile:
                print(f)
                ctt = infile.variables["CTT"][:]
                ctt = ctt.ravel()
                target_points = np.column_stack((lon[0,:], lat[0,:]))
                ctt_pixel =griddata(points=points, values=ctt, xi=target_points, method='nearest')
                gk2actt.append(np.pad(ctt_pixel, (0,maxsize-ctt_pixel.size), constant_values=65535))

gk2actt = np.array(gk2actt)
# .......................................................................
#===================================================================================
obsctt = gk2actt
bakctt = wrfctt

obsctt = np.where((obsctt==65535.0), np.nan, obsctt)
bakmax = np.nanmax(bakctt)
obsmax = np.nanmax(obsctt)
bakctt = np.where(np.isnan(bakctt), bakmax, bakctt)
obsctt = np.where(np.isnan(obsctt), obsmax, obsctt)

qc_imsi = qc
qc = np.where((bakctt==bakmax)&(obsctt==obsmax), 0, qc)
qc = np.where((Ca<2), 0, qc)

qcmask = (isflg==0) & (qc==1) & (Ca<45)
latqc    = lat[qcmask]
lonqc    = lon[qcmask]
bakqc    = bak[qcmask]
bakclrqc = bakclr[qcmask]
obsqc    = obs[qcmask]
ombqc    = obsqc-bakqc

Coqc = abs(obsqc-bakclrqc)
Cmqc = abs(bakqc-bakclrqc)
Caqc = (Coqc+Cmqc)/2
bakcttqc = bakctt[qcmask]
obscttqc = obsctt[qcmask]

def calc_lowessn(x_train, y_train, lowess_frac=0.01):
    """
    Apply LOWESS
    """
    lowess_smoothed = lowess(y_train, x_train, frac=lowess_frac)
    sorted_x = lowess_smoothed[:, 0]
    sorted_y = lowess_smoothed[:, 1]
    return sorted_x, sorted_y


bakmask = ((obsctt-bakctt)<0) & (bakctt>TEMP) & (isflg==0) & (qc==1) & (Ca>2)
obsmask = ((obsctt-bakctt)>0) & (obsctt>TEMP) & (isflg==0) & (qc==1) & (Ca>2)
# cloud formation
cfmask = ~(bakmask|obsmask) & (isflg==0) & (qc==1)
# cloud property
cpmask = (~cfmask) & (isflg==0) & (qc==1)

mask6 = ((obsctt==obsmax) & (bakctt==bakmax))
clrmask = (Ca<=2) & (isflg==0) & (qc_imsi==1)
# remain mask
remask = (~cfmask) & (~cpmask)

#.............................................bias correction (1)
x_train = obsctt[cpmask]-bakctt[cpmask]
y_train = omb[cpmask]
sorted_xn, sorted_yn = calc_lowessn(x_train, y_train, lowess_frac=span)
lowess_cor_yn = np.interp(x_train, sorted_xn, sorted_yn)
cor_yn = y_train - lowess_cor_yn*corp

#.............................................bias correction (2)
x_trainc = obsctt[cfmask]-bakctt[cfmask]
y_trainc = omb[cfmask]
sorted_xnc, sorted_ync = calc_lowessn(x_trainc, y_trainc, lowess_frac=span)
lowess_cor_ync = np.interp(x_trainc, sorted_xnc, sorted_ync)
cor_ync = y_trainc - lowess_cor_ync*corp

sorted_xnc2, sorted_ync2 = calc_lowessn(x_trainc, cor_ync, lowess_frac=span)
sorted_xn2, sorted_yn2 = calc_lowessn(x_train, cor_yn, lowess_frac=span)
#............................................ obs err test
ombs_bc = np.concatenate([cor_ync, cor_yn, omb[remask]])
Casqc = np.concatenate([Ca[cfmask], Ca[cpmask], Ca[remask]])
ombs_nobc = np.concatenate([y_trainc, y_train, omb[remask]])
lonsqc = np.concatenate([lon[cfmask], lon[cpmask],lon[remask]])
latsqc = np.concatenate([lat[cfmask], lat[cpmask],lat[remask]])
baksqc = np.concatenate([bak[cfmask], bak[cpmask],bak[remask]])

#................................ make dat file !!
# domain . . . 

imax, jmax = 784, 784
lon_array = np.full((imax,jmax), 999.)
lat_array = np.full((imax,jmax), 999.)
file_path = f"/data/latlon.out"

i = None
j = None
lat = None
lon = None
with open(file_path, "r") as f:
    for _ in range(199):
        next(f)
    for line in f:
        if line.startswith(" i:"):
            i = int(line.split()[1])
        elif line.startswith(" j:"):
            j = int(line.split()[1])
        elif "lat" in line:
            lat = float(line.split()[1])
        elif "lon" in line:
            lon = float(line.split()[1])

            if None not in (i, j, lat, lon):
            #if lat is not None and lon is not None:
            #    print(lat)
                lat_array[i,j] = round(lat,4)
                lon_array[i,j] = round(lon,4)
                i = j = lat = lon = None

lat_target = lat_array.ravel()
lon_target = lon_array.ravel()

tb_target = griddata(
        points=(lonsqc, latsqc),
        values = ombs_bc,
        xi=(lon_target, lat_target),
        method='nearest',
        fill_value=999.0
)
cor_y2d = tb_target.reshape(lat_array.shape)

file_path = bcout_dir+"ctt_newtransform.dat"
with open(file_path, "wb") as f:
    cor_y2d.astype('>f4').tofile(f)

print("Done making CTT file . . . . .")
