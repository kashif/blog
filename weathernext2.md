---
title: "WeatherNext 2 in 🤗 Transformers"
thumbnail: /blog/assets/weathernext2/thumbnail.png
authors:
- user: kashif
---

# WeatherNext 2 in 🤗 Transformers

A grid operator planning for tomorrow needs more than a single wind forecast. The range of plausible outcomes helps them decide how much reserve power to keep available. The same idea applies to flood planning, shipping routes, and hurricane preparedness. A forecast is more useful when it tells you how much the answer could change.

WeatherNext 2, developed by Google DeepMind and Google Research, is now available in Transformers. You can run one forecast, sample an ensemble, or fine-tune the model on paired weather fields. The community has converted the original JAX checkpoints to PyTorch and published them on the Hub. [Transformers release](https://github.com/huggingface/transformers/releases/tag/v5.26.0) · [WeatherNext2 collection](https://huggingface.co/collections/weathernext-community/weathernext2-6b116717b61e0de8575b5508)

## Why AI weather models matter

Numerical weather prediction starts with an estimate of the atmosphere and solves equations for how it evolves. Those systems are vital to modern forecasting. They also take substantial computing power, especially when forecasters run the model many times to estimate uncertainty.

A learned model takes a different route. It learns how weather fields evolve from historical examples, then predicts the next state with a forward pass. Once trained, a model can generate many forecast members quickly enough to make more frequent updates or larger ensembles practical. That matters when a decision depends on the chance of crossing a threshold, such as wind speeds that could shut down a turbine or rainfall that could overwhelm a drainage system. Models like WeatherNext 2 still depend on good initial conditions, which operational weather systems help provide. [Google’s WeatherNext 2 announcement](https://blog.google/innovation-and-ai/models-and-research/google-deepmind/weathernext-2/)

Cyclones show why the distribution matters. Plausible storm tracks that start close together can put different coastlines at risk days later. The WeatherNext team evaluated its cyclone system with forecasters, studying track and intensity alongside the spread of plausible outcomes. Operational warnings come from meteorological agencies. [Google DeepMind’s cyclone study](https://deepmind.google/blog/weathernext-ai-model-achieves-breakthrough-in-forecasting-cyclones/)

## From a weather map to an ensemble

WeatherNext 2 is based on a Functional Generative Network, or FGN. Start with two maps of the atmosphere, six hours apart. The model encodes the grid fields and passes information to a triangular mesh around the Earth. Local attention updates the mesh, and a second graph network sends those updates back to the latitude–longitude grid. A prediction head produces the next weather fields. For several variables, it predicts a change from the last input frame, which the feature extractor converts back to physical values. [Transformers model docs](https://huggingface.co/docs/transformers/main/en/model_doc/weathernext2)

![WeatherNext 2 maps two input frames onto a mesh, updates the mesh with local attention, and maps the results back to a forecast grid. A random vector conditions each ensemble member.](assets/weathernext2/architecture.drawio.png)

![Three close-ups show nearby grid points sending information to a mesh node, mesh neighbors updating that node through attention, and the vertices of a mesh triangle sending information to a grid point.](assets/weathernext2/grid-mesh-detail.drawio.png)

*The squares are latitude–longitude grid points and the circles are mesh nodes. Each panel highlights the information flowing into one point. The same operations run across the globe.*

Each member starts from the same weather fields. What changes is a 32-dimensional random vector that conditions the network. The model learns how those perturbations should affect the forecast. To forecast farther ahead, feed each member’s prediction back into the model, along with its preceding frame, and sample fresh noise for the next six-hour step. That gives you a collection of trajectories to summarize as a mean, a spread, or the fraction of members above a threshold.

Google reports that WeatherNext 2 improved on its predecessor, WeatherNext Gen, on 99.9% of the variable and lead-time combinations it evaluated out to 15 days. In a separate comparison, the operational WeatherNext 2 ensemble mean placed **second out of ten** on Brightband’s Operational WeatherBench for global 850 hPa temperature. It scored 1.27 K RMSE across forecast days 1–7 in the 28-cycle snapshot ending November 13, 2026. Other variables, lead times, and dates have their own rankings. [Google’s benchmark results](https://developers.google.com/weathernext/guides/research) · [Operational WeatherBench](https://owb.brightband.com/)

The public collection includes full-resolution **0.25°** WeatherNext 2 and WeatherNext Cyclones checkpoints, plus a **1° Mini** checkpoint for experimenting with less memory. The two full-resolution families each have four independently trained runs. Sampling multiple members from a checkpoint is also supported, including on Mini. The original code is Apache 2.0 and the released weights are CC BY 4.0. [Original WeatherNext repository](https://github.com/google-deepmind/weathernext) · [Community checkpoints](https://huggingface.co/collections/weathernext-community/weathernext2-6b116717b61e0de8575b5508)

## Run a forecast in Transformers

Earth2Studio fetches and caches the public 1° HRES sample for 7 October 2024 from Google Cloud Storage. Google’s official notebook and Earth2Studio’s WeatherNext Cyclones Mini wrapper use this same case. The first two frames initialize the forecast and the third is valid six hours later. The fixed date lets you reproduce the maps below. The full WeatherNext 2 checkpoint expects additional 100 m wind inputs. [Original demo notebook](https://github.com/google-deepmind/weathernext/blob/main/docs/weathernext2/wn2_demo.ipynb) · [Earth2Studio Mini wrapper](https://github.com/NVIDIA/earth2studio/blob/main/earth2studio/models/px/weathernext2_cyclones.py)

```bash
pip install "transformers>=5.26.0" "earth2studio>=1.0.0" peft cartopy matplotlib
```

```python
import numpy as np
import torch
import xarray as xr
from earth2studio.models.auto import Package
from transformers import WeatherNext2FeatureExtractor, WeatherNext2ForWeatherForecasting

repo = "weathernext-community/weathernext2-mini"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
processor = WeatherNext2FeatureExtractor.from_pretrained(repo)
model = WeatherNext2ForWeatherForecasting.from_pretrained(repo, use_kernels=False).to(device)

package = Package("gs://dm_graphcast/weathernext2", fs_options={"token": "anon"})


def load_case(processor, resolution):
    sample = package.resolve(
        "dataset/source-hres_forecast_init-2024-10-07 00:00:00_"
        f"res-{resolution}_levels-13_steps-01.nc"
    )
    ds = (
        xr.load_dataset(sample, engine="h5netcdf")
        .sortby("lat")
        .sel(level=processor.pressure_levels)
        .transpose("batch", "time", "level", "lat", "lon")
    )
    history = ds.isel(time=slice(0, processor.num_input_timesteps))
    next_frame = ds.isel(time=processor.num_input_timesteps)
    state = {
        name: history[name].values.astype(np.float32)
        for name in processor.input_variables
        if name not in processor.forcing_variables
    }
    timestamps = history.datetime.values.astype("datetime64[s]").astype(np.int64)
    state.update(processor.compute_forcings(timestamps))
    valid_time = next_frame.datetime.values.astype("datetime64[s]").astype(np.int64)
    return ds, state, next_frame, valid_time


ds, state, next_frame, valid_time = load_case(processor, resolution="1.0")
```

### One forecast and an ensemble

`generate` handles normalization, draws the noise, and returns forecasts in physical units. Set `num_members=1` for one trajectory. Each increment in `num_steps` adds six hours. The `batch_size` argument controls how many members run together, so reducing it can lower the peak working memory.

```python
model.eval()

def temperature_forecast(num_members):
    result = model.generate(
        state=state,
        feature_extractor=processor,
        seconds_since_epoch=valid_time,
        num_steps=1,
        num_members=num_members,
        batch_size=2,
        generator=torch.Generator().manual_seed(7),
    )
    return result.forecasts[0]["2m_temperature"].cpu() - 273.15

single = temperature_forecast(num_members=1)[0]
members = temperature_forecast(num_members=8)
```

Store the ensemble in Earth2Studio’s `XarrayBackend` so each array carries its member and grid coordinates. Then use the Cartopy and Matplotlib pattern from Earth2Studio’s ensemble example to draw the forecast. [Earth2Studio ensemble example](https://github.com/NVIDIA/earth2studio/blob/main/examples/01_getting_started/03_ensemble_workflow.py)

```python
import cartopy.crs as ccrs
import matplotlib.pyplot as plt
from earth2studio.io import XarrayBackend
from earth2studio.statistics import mean as ensemble_mean

io = XarrayBackend()
coords = {"ensemble": np.arange(len(members)), "lat": ds.lat.values, "lon": ds.lon.values}
field = xr.DataArray(members.numpy(), dims=list(coords), coords=coords, name="t2m", attrs={"units": "°C"})
io.add_array(field)
io.write(field)
temperature = io.root["t2m"]

fig, axes = plt.subplots(
    1, 3, figsize=(12, 3.5), layout="constrained",
    subplot_kw={"projection": ccrs.Robinson()},
)
mean = ensemble_mean(["ensemble"])(temperature)
spread = temperature.std("ensemble")
for ax, field, title in zip(axes, (single, mean, spread), ("One member", "Ensemble mean", "Ensemble spread")):
    is_spread = title == "Ensemble spread"
    image = ax.pcolormesh(
        temperature.lon, temperature.lat, field,
        transform=ccrs.PlateCarree(),
        cmap="cividis" if is_spread else "RdBu_r",
        vmin=0 if is_spread else -50,
        vmax=1.5 if is_spread else 40,
    )
    ax.set_global()
    ax.coastlines(linewidth=0.4)
    ax.set_title(title)
    fig.colorbar(image, ax=ax, orientation="horizontal", shrink=0.78, label="°C")
fig.savefig("temperature-ensemble.png", dpi=150)
```

![Global maps of the six-hour forecast of 2 m temperature from one Mini member and the mean and standard deviation across eight members.](assets/weathernext2/temperature-ensemble.png)

*WeatherNext 2 Mini, initialized at 00:00 UTC on 7 October 2024 and valid at 06:00 UTC. The first two panels share a temperature scale. The third shows the standard deviation across eight members. Spread measures how much the members disagree for this case.*

The single member and the mean look similar at global scale. The spread map brings out areas such as western North America where individual members disagree more.

### Map wind exceedance across 32 members

What fraction of forecasts reaches gale-force winds at a given location? Start with both 10 m wind components, calculate wind speed at each forecast time, and take the maximum for each member. Then count the members that reach the threshold at each grid point and divide by 32.

For these maps we used the archived Hurricane Milton case and the 1° WeatherNext Cyclones Mini checkpoint, published as `weathernext2-mini`. We stored each member’s peak winds in Earth2Studio’s `XarrayBackend` and used its `mean(["ensemble"])` statistic to average the threshold flags. With 32 members, one member contributes 3.125 percentage points.

```python
peak_winds = []
for offset in range(0, 32, 4):
    rollout = model.generate(
        state=state,
        feature_extractor=processor,
        seconds_since_epoch=valid_time,
        num_steps=4,
        num_members=4,
        generator=torch.Generator().manual_seed(7 + offset),
    )
    wind = torch.stack([
        torch.hypot(step["10m_u_component_of_wind"], step["10m_v_component_of_wind"]).cpu()
        for step in rollout.forecasts
    ])
    peak_winds.append(wind.amax(dim=0))
    del rollout

coords = {"ensemble": np.arange(32), "lat": ds.lat.values, "lon": ds.lon.values}
peak = xr.DataArray(
    torch.cat(peak_winds).numpy() / 0.514444,
    dims=list(coords),
    coords=coords,
    name="peak_wind",
    attrs={"units": "kt"},
)
io = XarrayBackend()
io.add_array(peak)
io.write(peak)
average = ensemble_mean(["ensemble"])
probability = {
    threshold: average((io.root["peak_wind"] >= threshold).astype(np.float32))
    for threshold in (34, 50, 64)
}
```

![Three Gulf of Mexico maps show the fraction of 32 WeatherNext 2 Mini members that reach 34, 50, and 64 knots at a grid point in the first 24 forecast hours.](assets/weathernext2/milton-wind-exceedance.png)

*Initialized on 7 October 2024 at 00:00 UTC. Each panel uses the peak gridded 10 m wind across the +6, +12, +18, and +24 hour snapshots for each member.*

At the grid point with the strongest agreement, 24 of 32 members reached 34 kt. The highest count for 50 kt was one member, and every grid point stayed below 64 kt. These are winds on the 1° forecast grid. The model also predicts storm-centered intensity and wind radii as separate fields.

### Fine-tune with PEFT and LoRA

The training example uses the same file Earth2Studio downloaded for inference. Its 18:00 and 00:00 UTC frames form the input state. The 06:00 UTC frame supplies the target fields, including the cyclone diagnostics. Transformers prepares the input and target tensors, draws two ensemble members, and computes the loss. This gives us one reproducible training pair from the archived HRES sample.

PEFT adds rank-8 LoRA adapters to the two linear layers in the forecast head. Only the adapters train, and you can save them separately from the original checkpoint. For a real fine-tuning run, build these pairs across many dates, keep the variables and grid consistent with the checkpoint, and evaluate on dates held out from training. [PEFT LoRA docs](https://huggingface.co/docs/peft/main/en/package_reference/lora)

The model uses the continuous ranked probability score (CRPS). In this implementation, it rewards members for being close to the target while accounting for the distances between members. The unbiased ensemble estimator needs at least two draws per initial condition. The feature extractor prepares the targets in the same representation as the model output. [Transformers fine-tuning docs](https://huggingface.co/docs/transformers/main/en/model_doc/weathernext2#fine-tuning)

```python
from peft import LoraConfig, get_peft_model

targets = {name: next_frame[name].values.astype(np.float32) for name in processor.target_variables}
batch = processor(
    state,
    seconds_since_epoch=valid_time,
    targets=targets,
    num_members=2,
    generator=torch.Generator().manual_seed(7),
).to(device=device, dtype=model.dtype)

torch.manual_seed(7)
adapter = get_peft_model(
    model,
    LoraConfig(r=8, lora_alpha=16, target_modules=["head.mlp.fc1", "head.mlp.fc2"]),
)
adapter.train()
optimizer = torch.optim.AdamW((p for p in adapter.parameters() if p.requires_grad), lr=3e-4)

optimizer.zero_grad(set_to_none=True)
loss = adapter(**batch).loss
before = loss.detach().item()
loss.backward()
optimizer.step()

adapter.eval()
with torch.no_grad():
    after = adapter(**batch).loss.item()
print(f"Training batch CRPS: {before:.4f} → {after:.4f}")
adapter.save_pretrained("weathernext2-mini-lora")
```

![Continuous ranked probability score on the same Mini training batch before and after one LoRA update.](assets/weathernext2/head-finetuning.png)

*The LoRA update trains 13,096 parameters. The weighted CRPS fell from 1.1113 to 1.1107 on the same batch, using the same noise draws. Forecast skill needs a held-out evaluation with multiple dates and lead times.*

### Forecast tropical cyclones

The dedicated WeatherNext Cyclones checkpoints produce a global weather forecast and 17 gridded cyclone diagnostics at 0.25°. These fields describe where a storm could be, its maximum sustained wind and central pressure, and how far winds extend into each quadrant at 34, 50, and 64 knots. Sampling several members gives you a range of possible storm structures. To turn the evolving gridded fields into storm tracks, pass them to the tracker from the original WeatherNext project. [Cyclone overview](https://deepmind.google/blog/weathernext-ai-model-achieves-breakthrough-in-forecasting-cyclones/) · [Tracking notebook](https://github.com/google-deepmind/weathernext/blob/main/docs/cyclones/demo_gridding_and_tracking.ipynb)

`weathernext-community/weathernext-cyclones` is the first of four independently trained runs. The other three have their own repos, named `weathernext-cyclones-model2` through `weathernext-cyclones-model4`. The default revision is from the release trained through 2024, used during the 2025 Atlantic hurricane season. The `<2023` and `<2024` revisions have earlier training cutoffs for historical evaluation. [Original checkpoint documentation](https://github.com/google-deepmind/weathernext#provided-pretrained-models) · [Community Cyclones checkpoint](https://huggingface.co/weathernext-community/weathernext-cyclones)

Use the same `load_case` helper to get the 0.25° inputs. Install the `kernels` package for this example, which uses the Hub kernels to limit working memory on a supported GPU. [Transformers kernel docs](https://huggingface.co/docs/transformers/main/en/model_doc/weathernext2#faster-inference-with-a-fused-kernel)

```python
cyclone_repo = "weathernext-community/weathernext-cyclones"
cyclone_processor = WeatherNext2FeatureExtractor.from_pretrained(cyclone_repo)
cyclone_model = WeatherNext2ForWeatherForecasting.from_pretrained(
    cyclone_repo, device_map="auto", use_kernels=True,
)
_, cyclone_state, _, cyclone_time = load_case(cyclone_processor, resolution="0.25")

inputs = cyclone_processor(
    cyclone_state,
    seconds_since_epoch=cyclone_time,
    generator=torch.Generator().manual_seed(7),
).to(device=cyclone_model.device, dtype=cyclone_model.dtype)
with torch.no_grad():
    outputs = cyclone_model(**inputs)
diagnostics = cyclone_processor.postprocess_forecasts(outputs.prediction, cyclone_state)
print(diagnostics["cyclone_exists_gaussian_unit_mode"].shape)  # [1, 721, 1440]
```

## What’s next

Try a multi-step forecast by changing `num_steps`, then look at how the ensemble spread changes with lead time. For comparisons across models or initial conditions, use consistent data, lead times, and scoring. WeatherBench 2 is a starting point for that evaluation. [WeatherBench 2](https://sites.research.google/gr/weatherbench/)

The community checkpoints give researchers a way to run the same model locally, inspect individual members, and share reproducible comparisons or fine-tuned variants. [WeatherNext2 collection](https://huggingface.co/collections/weathernext-community/weathernext2-6b116717b61e0de8575b5508) · [Transformers documentation](https://huggingface.co/docs/transformers/main/en/model_doc/weathernext2)
