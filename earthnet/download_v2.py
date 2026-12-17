import os
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path

import numpy as np
import xarray as xr
from huggingface_hub import HfApi, hf_hub_download, snapshot_download
from tqdm import tqdm

HF_REPO = "earthnet2021/greenearthnet"

SPLITS = {
    "earthnet2021x": ["train", "iid", "ood", "extreme", "seasonal"],
    "greenearthnet": [
        "train",
        "val_chopped",
        "iid_chopped",
        "ood-t_chopped",
        "ood-s_chopped",
        "ood-st_chopped",
    ],
}
# Both names point to the same files on Hugging Face; any split of either list works with either name.
ALL_SPLITS = sorted(set(SPLITS["earthnet2021x"]) | set(SPLITS["greenearthnet"]))


def _check(dataset, split):
    if dataset == "earthnet2023":
        raise ValueError(
            "EarthNet2023 - Africa is no longer hosted (the MPI-BGC MinIO server has been switched off). "
            "Please contact the EarthNet team if you need it."
        )
    if dataset not in SPLITS:
        raise ValueError(f"Unknown dataset {dataset!r}, choose from {list(SPLITS)}.")
    if split != "all" and split not in ALL_SPLITS:
        raise ValueError(f"Unknown split {split!r}, choose 'all' or one of {ALL_SPLITS}.")


@contextmanager
def _proxy(proxy):
    """Route Hugging Face requests through an http proxy, if given."""
    if not proxy:
        yield
        return
    old = {k: os.environ.get(k) for k in ("HTTP_PROXY", "HTTPS_PROXY")}
    os.environ.update(HTTP_PROXY=proxy, HTTPS_PROXY=proxy)
    try:
        yield
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


@lru_cache(maxsize=None)
def _repo_files():
    return tuple(HfApi().list_repo_files(HF_REPO, repo_type="dataset"))


def download(
    dataset="earthnet2021x",
    split="train",
    save_directory="data/",
    proxy=None,
    limit=None,
):
    """Download GreenEarthNet (also known as EarthNet2021x) from Hugging Face.

    Files come from https://huggingface.co/datasets/earthnet2021/greenearthnet and are saved as
    `save_directory/dataset/split/region/cubename.nc`. Ensure you have enough free disk space: all
    splits together take about 280 GB.

    Args:
        dataset (str): `"greenearthnet"` (recommended) or `"earthnet2021x"`; both name the same files.
        split (str): `"all"` (all splits of `SPLITS[dataset]`) or one of `ALL_SPLITS`: the GreenEarthNet
            splits `["train", "val_chopped", "iid_chopped", "ood-t_chopped", "ood-s_chopped",
            "ood-st_chopped"]` or the EarthNet2021-style test sets `["iid", "ood", "extreme", "seasonal"]`.
        save_directory (str): The directory where the data shall be saved in, we recommend data/
        proxy (str, optional): If you need to use a http-proxy to access the internet, you may specify it here.
        limit (int, optional): If you only want to download a certain number of samples, you can set a limit here.
    """
    _check(dataset, split)
    if split == "all":
        for split in SPLITS[dataset]:
            download(
                dataset=dataset,
                split=split,
                save_directory=save_directory,
                proxy=proxy,
                limit=limit,
            )
        return

    local_dir = Path(save_directory) / dataset
    print(f"Downloading files of {dataset}, split {split}")
    with _proxy(proxy):
        if limit is None:
            snapshot_download(
                HF_REPO,
                repo_type="dataset",
                allow_patterns=f"{split}/*/*.nc",
                local_dir=local_dir,
            )
        else:
            files = sorted(f for f in _repo_files() if f.startswith(f"{split}/") and f.endswith(".nc"))
            for file in tqdm(files[:limit]):
                hf_hub_download(HF_REPO, file, repo_type="dataset", local_dir=local_dir)
    print(f"Downloaded {dataset}, split {split}.")


def load_minicube(
    dataset="earthnet2021x",
    split="train",
    id="29SND_2018-09-03_2019-01-30_441_569_2745_2873_6_86_42_122",
    region=None,
    proxy=None,
):
    """Load a minicube of GreenEarthNet (also known as EarthNet2021x) from Hugging Face.

    The file is downloaded to the Hugging Face cache (see `HF_HOME`) and opened with xarray.

    Args:
        dataset (str): `"greenearthnet"` or `"earthnet2021x"`; both name the same files.
        split (str): The split, one of `ALL_SPLITS`.
        id (str): The id of the minicube (its file name without `.nc`).
        region (str, optional): The folder the minicube is in, e.g. a Sentinel-2 tile such as `"29SND"`
            or a period such as `"JAS17"`. If not given, it is looked up.
        proxy (str, optional): If you need to use a http-proxy to access the internet, you may specify it here.
    """
    _check(dataset, split)
    with _proxy(proxy):
        if region:
            file = f"{split}/{region}/{id}.nc"
        else:
            matches = [f for f in _repo_files() if f.startswith(f"{split}/") and f.endswith(f"/{id}.nc")]
            if not matches:
                raise FileNotFoundError(f"Minicube {id} not found in split {split}.")
            file = matches[0]
        path = hf_hub_download(HF_REPO, file, repo_type="dataset")

    return xr.open_dataset(path)


def load_en21x_as_npz(minicube_path):
    """Load a minicube from the EarthNet2021x dataset as an EarthNet2021-like fake NPZ
    Will return a dictionary with keys `['highresdynamic', 'highresstatic', 'mesodynamic', 'mesostatic']` as in the `.npz` files from EarthNet2021.

    Attention!
        - `highresdynamic` has just 5 channels (like in the EarthNet2021 test sets)
        - mesoscale data is just a single value repeated over the 80x80 mesoscale grid
        - the COPDEM in EarthNet2021x has slightly higher resolution than the EU-DEM from EarthNet2021.
        - This function returns a dictionary and not a `numpy.lib.npyio.NpzFile`
    Args:
        minicube_path (str): Path to the minicube from EarthNet2021x to be loaded as a fake NPZ.

    """

    minicube = xr.open_dataset(minicube_path)

    # minicube["s2_mask"] = minicube.s2_mask.where(minicube.s2_mask == 0.0, 1.0)
    minicube["s2_mask"] = minicube.s2_dlmask.where(
        minicube.s2_dlmask == 0, ~minicube.s2_SCL.isin([1, 2, 4, 5, 6, 7])
    )

    hrd_fake = (
        minicube[["s2_B02", "s2_B03", "s2_B04", "s2_B8A", "s2_mask"]]
        .to_array("band")
        .isel(time=slice(4, None, 5))
        .transpose("lat", "lon", "band", "time")
        .values
    )

    eobs_shift = xr.DataArray(
        data=[0.0, -900.0, 50.0, 50.0, 50.0],
        coords={"var": ["eobs_rr", "eobs_pp", "eobs_tg", "eobs_tn", "eobs_tx"]},
    )
    eobs_scale = xr.DataArray(
        data=[50.0, 200.0, 100.0, 100.0, 100.0],
        coords={"var": ["eobs_rr", "eobs_pp", "eobs_tg", "eobs_tn", "eobs_tx"]},
    )

    md_fake = (
        (
            (
                minicube[
                    ["eobs_rr", "eobs_pp", "eobs_tg", "eobs_tn", "eobs_tx"]
                ].to_array("var")
                + eobs_shift
            )
            / eobs_scale
        )
        .transpose("var", "time")
        .values[None, None, :, :]
        .repeat(80, 0)
        .repeat(80, 1)
    )

    hrs_fake = (minicube.cop_dem.values[:, :, None] + 2000) / 4000

    ms_fake = np.nanmean(hrs_fake) * np.ones((80, 80, 1))

    npz_fake = {
        "highresdynamic": hrd_fake,
        "highresstatic": hrs_fake,
        "mesodynamic": md_fake,
        "mesostatic": ms_fake,
    }

    return npz_fake


def load_en21x_as_npz_new(
    minicube_path,
    weather_as_vector=True,
    dl_mask=True,
    static_vars=["cop_dem", "nasa_dem", "alos_dem", "esawc_lc", "geom_cls"],
):
    """Load a minicube from the EarthNet2021x dataset as an EarthNet2021-like fake NPZ

    Will return a dictionary with keys `['highresdynamic', 'highresstatic', 'mesodynamic', 'mesostatic']` as in the `.npz` files from EarthNet2021.

    Attention!
        - `highresdynamic` has just 5 channels (like in the EarthNet2021 test sets)
        - mesoscale data is just a single value repeated over the 80x80 mesoscale grid
        - the COPDEM in EarthNet2021x has slightly higher resolution than the EU-DEM from EarthNet2021.
        - This function returns a dictionary and not a `numpy.lib.npyio.NpzFile`

    Args:
        minicube_path (str): Path to the minicube from EarthNet2021x to be loaded as a fake NPZ.

    """

    minicube = xr.open_dataset(minicube_path)

    if dl_mask:
        minicube["s2_mask"] = minicube.s2_dlmask.where(
            minicube.s2_dlmask == 0, ~minicube.s2_SCL.isin([1, 2, 4, 5, 6, 7])
        )
    else:
        minicube["s2_mask"] = minicube.s2_mask.where(minicube.s2_mask == 0.0, 1.0)

    hrd_fake = (
        minicube[["s2_B02", "s2_B03", "s2_B04", "s2_B8A", "s2_mask"]]
        .to_array("band")
        .isel(time=slice(4, None, 5))
        .transpose("lat", "lon", "band", "time")
        .values
    )

    eobs_shift = xr.DataArray(
        data=[
            0.0,
            -900.0,
            50.0,
            50.0,
            50.0,
            -77.54440854529798,
            -2.732927619847993,
            -126.47924227500346,
        ],
        coords={
            "var": [
                "eobs_rr",
                "eobs_pp",
                "eobs_tg",
                "eobs_tn",
                "eobs_tx",
                "eobs_hu",
                "eobs_fg",
                "eobs_qq",
            ]
        },
    )
    eobs_scale = xr.DataArray(
        data=[
            50.0,
            200.0,
            100.0,
            100.0,
            100.0,
            13.511387994026359,
            1.4870108944469236,
            97.05522895011327,
        ],
        coords={
            "var": [
                "eobs_rr",
                "eobs_pp",
                "eobs_tg",
                "eobs_tn",
                "eobs_tx",
                "eobs_hu",
                "eobs_fg",
                "eobs_qq",
            ]
        },
    )

    if weather_as_vector:
        md_fake = (
            (
                (
                    minicube[
                        [
                            "eobs_rr",
                            "eobs_pp",
                            "eobs_tg",
                            "eobs_tn",
                            "eobs_tx",
                            "eobs_hu",
                            "eobs_fg",
                            "eobs_qq",
                        ]
                    ].to_array("var")
                    + eobs_shift
                )
                / eobs_scale
            )
            .transpose("var", "time")
            .values
        )
    else:
        md_fake = (
            (
                (
                    minicube[
                        ["eobs_rr", "eobs_pp", "eobs_tg", "eobs_tn", "eobs_tx"]
                    ].to_array("var")
                    + eobs_shift
                )
                / eobs_scale
            )
            .transpose("var", "time")
            .values[None, None, :, :]
            .repeat(80, 0)
            .repeat(80, 1)
        )

    if len(static_vars) > 0:
        static_mean = xr.DataArray(
            data=[-2000.0, -2000.0, -2000.0, 0.0, 0.0],
            coords={
                "variable": ["cop_dem", "nasa_dem", "alos_dem", "esawc_lc", "geom_cls"]
            },
        )
        static_std = xr.DataArray(
            data=[4000.0, 4000.0, 4000.0, 1.0, 1.0],
            coords={
                "variable": ["cop_dem", "nasa_dem", "alos_dem", "esawc_lc", "geom_cls"]
            },
        )
        hrs_fake = (
            ((minicube[static_vars].to_array("variable") - static_mean) / static_std)
            .transpose("lat", "lon", "variable")
            .values
        )
    else:
        hrs_fake = (minicube.cop_dem.values[:, :, None] + 2000) / 4000

    ms_fake = np.nanmean(hrs_fake[:, :, 0]) * np.ones((80, 80, 1))

    npz_fake = {
        "highresdynamic": hrd_fake,  # H W C T
        "highresstatic": hrs_fake,  # H W C
        "mesodynamic": md_fake,  # C T
        "mesostatic": ms_fake,  # H W 1
    }

    return npz_fake
