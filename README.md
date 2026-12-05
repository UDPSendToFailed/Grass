# Grass

Someone told you to go touch grass, so here is a real-time perennial ryegrass (*Lolium perenne*) and soil simulator running on CUDA and DirectX 12.

<p align="center">
  <img src="media/Grass_1.png" alt="Fresh ryegrass canopy on a cutaway soil block" width="720">
</p>

<table>
  <tr>
    <td align="center"><img src="media/Grass_2.png" alt="Canopy with fallen litter"><br><sub>Canopy starting to shed litter</sub></td>
    <td align="center"><img src="media/Grass_3.png" alt="Poured water ponding between blades"><br><sub>Poured water ponding on the surface</sub></td>
  </tr>
  <tr>
    <td align="center"><img src="media/Grass_4.png" alt="Acidic soil stress"><br><sub>Acidic soil stress</sub></td>
    <td align="center"><img src="media/Grass_5.png" alt="Humid recovery with regrowth over dead litter"><br><sub>Humid recovery and regrowth</sub></td>
  </tr>
</table>

## What this actually does

Most games fake grass with a flat green card wobbling in a vertex shader. This is not that.

This is a real patch of turf simulated from the dirt up on your GPU. Every single blade is physically attached to its own underground root network, drinks water and nutrients out of a 3D soil block, grows at real spring elongation speeds, and reacts to whatever you do to it.

You can run it at real-time 1x speed to brush your hand through the blades and watch them spring back, or crank the clock up to 1 day per second (`86400x`). At fast speeds you can watch roots dive into wet loam, morning dew bead up and freeze into frost, vernalized stems bolt into seed heads and reseed bare dirt, or cut clippings slowly rot back into soil.

You can also just torture it. Flood the dirt until the roots suffocate from low oxygen, dump the soil pH down to 4.5 until aluminum toxicity stunts the roots and locks out phosphorus, starve it of potassium until the leaf edges scorch, dig a crater and pour a puddle into it, or bake it in a 40 C drought until it collapses into straw. Slice the front of the dirt cube open at any time to see the wetting front and 3D root system underneath.

## Requirements

- Windows 10 or 11 (x64)
- NVIDIA RTX GPU with DXR 1.1 support (defaults to `all-major` for every architecture your installed CUDA Toolkit supports, or pass `-DCMAKE_CUDA_ARCHITECTURES=native` for faster single-GPU builds)
- CUDA Toolkit 12+ (tested with CUDA 13.5)
- Visual Studio 2022 Build Tools (MSVC C++20)
- Windows 10/11 SDK with `dxc.exe` (HLSL 6.6)
- CMake 3.24+

## Building and running

```powershell
cmake -B build -G "Visual Studio 17 2022" -A x64
cmake --build build --config Release
.\build\Release\grass_sim.exe
```

To run the 28-test physics and biology suite:

```powershell
ctest --test-dir build -C Release --output-on-failure
```

## Controls

Right-click drag orbits the camera and the scroll wheel zooms. Left-click and drag uses whichever tool is active in the sidebar:

- `Touch Grass` (default) brushes and parts blades with elastic spring-back.
- `Scissors` snips blades in 3D so the clippings fall and decompose.
- `Dig / Scoop` carves craters into the dirt and uproots grass.
- `Trample` compacts the soil and creases dry blades.
- `Pour Water` creates surface puddles that soak into the 3D soil.
- `Scatter Seeds` plants new seedlings that sprout juvenile roots.

You can also switch to First-Person mode (`WASD` to walk, `C` to crouch) to walk across a larger plot and leave footprints.

## Local MCP HTTP API

The loopback HTTP/JSON bridge is off by default. Pass `--mcp` (and optionally `--mcp-port <port>`, default `7842`) to turn it on for automated testing and live telemetry:

```powershell
.\build\Release\grass_sim.exe --mcp
```

- `GET /telemetry` returns live FPS, simulation hours, cell/blade/root counts, crown water potential, soil O2, soil pH, P/K status, mycorrhizal colonization %, leaf temperature, dew/frost depth, and bolting counts.
- `POST /command` accepts JSON actions such as `set_weather`, `set_time_scale`, `set_plot`, `set_camera`, `set_vernalization`, `set_soil_chemistry`, `apply_lime`, `apply_npk`, `apply_tool`, `mow`, `reset_lawn`, and `capture_screenshot`.

## Technical overview

All simulation buffers live on the GPU and share DXR mesh memory directly between CUDA and DX12 with zero CPU vertex or index copies. Small GPU-to-CPU readbacks run in the step loop for allocator counts, root-shoot coupling scalars, spawn events, and periodic HUD/MCP telemetry.

### Plant physiology and mechanics (`src/plant/`)
- Carbon fixation uses the Farquhar-von Caemmerer-Berry C3 model coupled to Medlyn stomatal conductance, local 3D canopy LAI shading, and 660/730 nm R:FR tillering triggers.
- Cell expansion uses Lockhart-Ortega viscoelastoplastic wall growth, meristem mitosis, Kedem-Katchalsky osmotic turgor, Weibull xylem cavitation (P50 = -2.0 MPa), and Munch phloem sugar transport.
- Tillers follow a 3-leaf phytomer architecture with a stiffer tubular basal sheath, collar/ligule, 350 GDD determinate leaf turnover, and a cold-vernalized long-day reproductive phase with spikelets and seed shatter.
- Cultivar presets switch between Diploid Turf (2x), Tetraploid Forage (4x), and Prostrate Wear-Tolerant lines (blade width, elongation rate, osmotic buffering, pigment, and growth habit), alongside a toggleable *Epichloe* fungal endophyte that buffers drought and heat stress at a small WSC carbon cost.
- Leaf temperature is updated from radiative heating/cooling and wind convective mixing to drive Magnus dew-point condensation, frost/rime deposition, foliar water uptake at high humidity, melting, and evaporation. Condensed dew spawns 3D physical water beads with Furmidge surface-tension pinning, viscous sliding, and dripping back into the soil.
- Blade motion combines anisotropic Cosserat cantilever bending and twist, Kelvin-Helmholtz honami wind waves, and a GPU 3D spatial-hash capsule contact solver to prevent inter-blade clipping.

### Soil physics, chemistry, and roots (`src/soil/`, `src/plant/root_system.cu`)
- Unsaturated water flow runs on a 3D implicit Richards solver (van Genuchten-Mualem) with USDA Loam, Quartz Sand, and Heavy Clay presets, 3D soil O2 diffusion, and a 2D shallow-water surface ponding layer.
- Surface deformation (craters, footprints, angle-of-repose slumping), compaction, and Wu-Waldron root reinforcement run on 2D heightfield and RAR fields coupled between `RichardsSolver3D` and `RootSystemSim`, with soil penetration resistance halting root growth above 2.0 MPa. A standalone 3D MLS-MPM granular soil solver also lives in `src/soil/mpm_soil.cu` and is validated in CTest.
- Each living blade owns a linked 3rd-order fibrous root network that supplies water, nitrate, phosphorus, potassium, and oxygen. Defoliation halts root elongation and triggers carbon-starvation dieback.
- Soil pH (4.0 to 8.5) gates N/P/K availability and drives Al3+ root toxicity below pH 5.5. Arbuscular mycorrhizal fungi (AMF) expand P foraging beyond local diffusion depletion zones.
- Fallen and senesced litter decomposes through RothC DPM/RPM/BIO/HUM pools, mineralizing or immobilizing nitrate based on C:N ratio.

### Rendering (`src/render/`, `shaders/`)
- `grass_rt.hlsl` uses DXR 1.1 inline `RayQuery` for stratified 4-sample soft shadows, 2nd-bounce indirect GI, backlit leaf translucency, glossy abaxial undersides vs. ribbed upper surfaces, real 1-bounce DXR puddle reflections, 3D refractive glass dew beads, Kasten-Young Rayleigh/Mie sky and Beer-Lambert clouds, cutaway glass root ray tracing, translucent refractive rain streaks, and procedural micro-textures generated by `proc_textures.hlsl`.
- `tests/` contains 28 CTests validating the hydrology, mechanics, biophysics, soil chemistry, cultivars, DXR interop, and MCP bridge.
