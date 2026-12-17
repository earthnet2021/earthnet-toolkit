# EarthNet Toolkit

The EarthNet2021 Toolkit.

# Documentation
Find more information on https://www.earthnet.tech.

# Install
```
pip install earthnet
```

# GreenEarthNet (recommended)

**GreenEarthNet is the EarthNet dataset we recommend for new work.** It is the successor of
EarthNet2021, at the same minicube locations, with netCDF files, a better cloud mask, land cover and
a vegetation score ([Benson et al., CVPR 2024](https://openaccess.thecvf.com/content/CVPR2024/html/Benson_Multi-modal_Learning_for_Geospatial_Vegetation_Forecasting_CVPR_2024_paper.html)).
During development it was called EarthNet2021x (`earthnet2021x`, `en21x`); both names give the same files.

It is hosted on Hugging Face: [earthnet2021/greenearthnet](https://huggingface.co/datasets/earthnet2021/greenearthnet) (since v0.4.0; before, on the MPI-BGC MinIO server).

Ensure you have enough free disk space! All splits together take about 280 GB.
```
import earthnet as en
en.download(dataset = "greenearthnet", split = "train", save_directory = "data_dir")
```
Where `data_dir` is the directory where GreenEarthNet shall be saved and `split` is `"all"` or one of:

- the GreenEarthNet splits used in the CVPR 2024 paper: `"train"`, `"val_chopped"`, `"iid_chopped"`, `"ood-t_chopped"`, `"ood-s_chopped"`, `"ood-st_chopped"`;
- the EarthNet2021-style test sets in the GreenEarthNet format, `"iid"`, `"ood"`, `"extreme"`, `"seasonal"`. They are not part of the CVPR 2024 paper but are still included, e.g. for comparison with EarthNet2021 results.

`split = "all"` with `dataset = "greenearthnet"` downloads the paper splits; with `dataset = "earthnet2021x"` it downloads `train` and the EarthNet2021-style test sets.

Load a single minicube without downloading a split:
```
mc = en.load_minicube(dataset = "greenearthnet", split = "train", id = "29SND_2017-06-10_2017-11-06_2105_2233_2873_3001_32_112_44_124")
```

When using GreenEarthNet, please cite:
```
Vitus Benson, Claire Robin, Christian Requena-Mesa, Lazaro Alonso, Nuno Carvalhais, José Cortés, Zhihan Gao, Nora Linscheid, Mélanie Weynants and Markus Reichstein.
Multi-modal learning for geospatial vegetation forecasting.
In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), 2024.
```

> **_NOTE:_** EarthNet2023 - Africa ([DOI 10.5281/zenodo.10659371](https://doi.org/10.5281/zenodo.10659371)) was hosted on the MPI-BGC MinIO server, which has been switched off. It is currently not available for download; please contact us if you need it.

# Scoring GreenEarthNet

Save your predictions for one test set in one folder in the following way:
`{pred_dir/region/cubename.nc}`
Name your NDVI prediction variable as `"ndvi_pred"`.

Then use the `data_dir/dataset/split` as the targets.

Then compute the normalized NSE over the full dataset:
```
import earthnet as en
scores = en.score_over_dataset(Path/to/targets, Path/to/predictions)
print(scores["veg_macro_score"])
```

Alternatively you can score a single minicube:
```
import earthnet as en
df = en.normalized_NSE(Path/to/target_minicube, Path/to/prediction_minicube)
print(df.describe())
```


# EarthNet2021 (original dataset)
The EarthNet2021 tarballs are hosted on Hugging Face at [earthnet2021/earthnet2021](https://huggingface.co/datasets/earthnet2021/earthnet2021) (since v0.3.12; earlier versions downloaded from GWDG ownCloud, which has been shut down). Files and checksums are unchanged.

Ensure you have enough free disk space! We recommend 1TB.
```
import earthnet as en
en.Downloader.get(data_dir, splits)
```
Where  `data_dir` is the directory where EarthNet2021 shall be saved and `splits` is `"all"`or a subset of `["train","iid","ood","extreme","seasonal"]`.


Alternatively if package was installed locally:
```
cd earthnet-toolkit/earthnet/
python download.py -h
python download.py "Path/To/Download/To" "all"
```
For using in the commandline.

# Use EarthNetScore
Save your predictions for one test set in one folder in one of the following ways:
`{pred_dir/tile/cubename.npz, pred_dir/tile/experiment_cubename.npz}`
Then use the Path/To/Download/To/TestSet as the targets.

Then use the EarthNetScore:
```
import earthnet as en
en.EarthNetScore.get_ENS(Path/to/predictions, Path/to/targets, data_output_file = Path/to/data.json, ens_output_file = Path/to/ens.json)
```

# Get Coordinates for a cube
Getting Lon-Lat-coordinates for a cube or tile is as simple as:
```
import earthnet as en
en.get_coords_from_cube(cubename, return_meso = False)
en.get_coords_from_tile(tilename)
```

# Plotting a cube
Creating a gallery view for a cube is done as follows:
```
import earthnet as en
import matplotlib.pyplot as plt
fig = en.cube_gallery(cubepath, variable = "ndvi")
plt.show()
```

Creating a NDVI timeseries view for a cube is done as follows:
```
import earthnet as en
import matplotlib.pyplot as plt
fig = en.cube_ndvi_timeseries(predpath, targpath)
plt.show()
```
